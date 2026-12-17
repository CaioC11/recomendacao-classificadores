"""Motor único de recomendação de classificadores via meta-aprendizado (OpenML-CC18).

Implementa integralmente o protocolo congelado na Seção 16 do decisions.md.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import PowerTransformer, StandardScaler


ImputacaoTipo = Literal["mediana", "knn"]
MetricaDistancia = Literal["manhattan", "euclidean"]
PonderacaoTipo = Literal["inverso_distancia", "uniforme"]


@dataclass(frozen=True)
class ConfigRecomendador:
    """Regras congeladas na Seção 16 do decisions.md."""
    max_nan_ratio: float = 0.30
    imputacao: ImputacaoTipo = "mediana"
    knn_imputer_neighbors: int = 5
    usar_power_transformer: bool = False
    metrica_distancia: MetricaDistancia = "manhattan"
    ponderacao: PonderacaoTipo = "inverso_distancia"
    eps_distancia: float = 1e-8
    limiar_materialidade: float = 0.005
    ks: tuple[int, ...] = (1, 3, 5, 7, 9)
    k_confirmatorio: int = 5
    limiar_correlacao: float | None = None  # 16.13: filtro de Spearman, desligado por padrão


class PreprocessadorDobra:
    """Ajusta filtros, imputação e escala APENAS nas N-1 bases de treino da dobra (Seção 16.2)."""
    def __init__(self, config: ConfigRecomendador) -> None:
        self.config = config
        self.selected_cols_: list[str] = []
        self.dropped_nan_cols_: list[str] = []
        self.dropped_var_cols_: list[str] = []
        self.pre_scaler_: StandardScaler | None = None
        self.imputer_: SimpleImputer | KNNImputer | None = None
        self.scaler_: StandardScaler | PowerTransformer | None = None

    def fit(self, X_train: pd.DataFrame) -> PreprocessadorDobra:
        if X_train.empty:
            raise ValueError("X_train não pode estar vazio.")

        #Corte de NaN (> 30% no treino da dobra)
        nan_ratio = X_train.isna().mean(axis=0)
        cols_nan_ok = nan_ratio[nan_ratio <= self.config.max_nan_ratio].index.tolist()
        self.dropped_nan_cols_ = [c for c in X_train.columns if c not in cols_nan_ok]

        #Corte de variância zero (nunique <= 1 no treino da dobra)
        X_sub = X_train[cols_nan_ok]
        cols_var_ok = [
            col for col in cols_nan_ok if X_sub[col].nunique(dropna=True) > 1
        ]
        self.dropped_var_cols_ = [c for c in cols_nan_ok if c not in cols_var_ok]

        if not cols_var_ok:
            raise ValueError("Nenhuma metacaracterística sobreviveu aos filtros da dobra.")

        #Filtro de correlação (16.13), ajustado só no treino da dobra
        if self.config.limiar_correlacao is not None:
            corr = X_train[cols_var_ok].corr(method="spearman").abs()
            mantidas: list[str] = []
            for col in cols_var_ok:
                if not (corr.loc[col, mantidas] > self.config.limiar_correlacao).any():
                    mantidas.append(col)
            cols_var_ok = mantidas

        self.selected_cols_ = cols_var_ok
        arr = X_train[self.selected_cols_].to_numpy(dtype=float, copy=True)

        #Imputação modular dos NaNs residuais
        if self.config.imputacao == "mediana":
            self.pre_scaler_ = None
            self.imputer_ = SimpleImputer(strategy="median")
            arr = self.imputer_.fit_transform(arr)
        elif self.config.imputacao == "knn":
            #Padroniza antes (ignorando NaN) para colunas de escala gigante
            self.pre_scaler_ = StandardScaler()
            arr = self.pre_scaler_.fit_transform(arr)
            n_viz = min(self.config.knn_imputer_neighbors, max(1, arr.shape[0] - 1))
            self.imputer_ = KNNImputer(n_neighbors=n_viz, weights="uniform")
            arr = self.imputer_.fit_transform(arr)
        else:
            raise ValueError(f"Imputação não suportada: {self.config.imputacao}")

        #Escalonamento final: StandardScaler (padrão) ou PowerTransformer (sensibilidade)
        if self.config.usar_power_transformer:
            self.scaler_ = PowerTransformer(method="yeo-johnson", standardize=True)
        else:
            self.scaler_ = StandardScaler()

        self.scaler_.fit(arr)
        saida = self.scaler_.transform(arr)
        if not np.isfinite(saida).all() or (np.ptp(saida, axis=0) == 0).any():
            raise ValueError("Pré-processamento gerou NaN/inf ou coluna constante.")
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self.scaler_ is None or self.imputer_ is None:
            raise RuntimeError("Chame fit() no treino antes de chamar transform().")

        arr = X[self.selected_cols_].to_numpy(dtype=float, copy=True)
        if self.pre_scaler_ is not None:
            arr = self.pre_scaler_.transform(arr)
        arr = self.imputer_.transform(arr)
        return self.scaler_.transform(arr)

    def fit_transform(self, X_train: pd.DataFrame) -> np.ndarray:
        return self.fit(X_train).transform(X_train)

def calcular_postos_normalizados(Y: pd.DataFrame) -> pd.DataFrame:
    """Converte desempenhos (maior=melhor) em postos normalizados r_tilde em [0, 1].
    r_tilde = (r_vf - 1) / (m_v - 1), onde 0.0 = melhor família e 1.0 = pior família.
    Empates recebem posto médio; células NaN permanecem NaN (sem imputação do alvo).
    """
    postos = Y.rank(axis=1, ascending=False, method="average")
    m_por_base = Y.notna().sum(axis=1)
    denominador = (m_por_base - 1).astype(float)

    r_tilde = postos.sub(1.0).div(denominador, axis=0)

    #Proteção defensiva se alguma base tiver apenas 1 família observada (m_v == 1)
    linhas_unitarias = m_por_base == 1
    if linhas_unitarias.any():
        mask_valido = Y.loc[linhas_unitarias].notna()
        r_tilde.loc[linhas_unitarias] = mask_valido.astype(float).where(mask_valido, np.nan) * 0.0

    return r_tilde


class BaselineRankingMedio:
    """Ordena famílias pelo posto normalizado médio nas N-1 bases de treino (menor = melhor)."""
    def __init__(self) -> None:
        self.postos_medios_: pd.Series = pd.Series(dtype=float)

    def fit(self, Y_train: pd.DataFrame) -> BaselineRankingMedio:
        r_tilde_train = calcular_postos_normalizados(Y_train)
        self.postos_medios_ = r_tilde_train.mean(axis=0, skipna=True)
        return self

    def predict_scores(self) -> pd.Series:
        """Retorna s_hat (menor = melhor posição recomendada)."""
        return self.postos_medios_.copy()


class KNNRecomendador:
    """k-NN sobre postos normalizados com agregação condicional de NaN."""
    def __init__(
        self,
        k: int = 5,
        metrica: MetricaDistancia = "manhattan",
        ponderacao: PonderacaoTipo = "inverso_distancia",
        eps: float = 1e-8,
    ) -> None:
        self.k = k
        self.metrica = metrica
        self.ponderacao = ponderacao
        self.eps = eps
        self.X_train_: np.ndarray | None = None
        self.R_train_: np.ndarray | None = None
        self.train_ids_: list[str] = []
        self.familias_: list[str] = []
        self.fallback_treino_: np.ndarray = np.array([], dtype=float)

    def fit(self, X_train_proc: np.ndarray, Y_train: pd.DataFrame) -> KNNRecomendador:
        self.X_train_ = np.asarray(X_train_proc, dtype=float)
        self.train_ids_ = [str(idx) for idx in Y_train.index]
        self.familias_ = list(Y_train.columns)

        r_tilde = calcular_postos_normalizados(Y_train)
        self.R_train_ = r_tilde.to_numpy(dtype=float, copy=True)

        #Fallback oficial: posto normalizado médio da família no treino da dobra
        self.fallback_treino_ = r_tilde.mean(axis=0, skipna=True).to_numpy(dtype=float)
        return self

    def _calcular_distancias(self, x_test: np.ndarray) -> np.ndarray:
        assert self.X_train_ is not None
        diff = self.X_train_ - x_test
        if self.metrica == "manhattan":
            return np.sum(np.abs(diff), axis=1)
        if self.metrica == "euclidean":
            return np.linalg.norm(diff, axis=1)
        raise ValueError(f"Métrica de distância não suportada: {self.metrica}")

    def _calcular_pesos(self, dists_validas: np.ndarray) -> np.ndarray:
        if self.ponderacao == "uniforme":
            return np.ones_like(dists_validas, dtype=float)
        if self.ponderacao == "inverso_distancia":
            return 1.0 / (dists_validas + self.eps)
        raise ValueError(f"Ponderação não suportada: {self.ponderacao}")

    def predict_one(
        self,
        x_test_proc: np.ndarray,
        retornar_vizinhos: bool = False,
    ) -> pd.Series | tuple[pd.Series, pd.DataFrame]:
        if self.X_train_ is None or self.R_train_ is None:
            raise RuntimeError("Chame fit() antes de predict_one().")

        x_vec = np.asarray(x_test_proc, dtype=float).reshape(-1)
        dists = self._calcular_distancias(x_vec)

        k_eff = min(self.k, len(dists))
        #mergesort garante desempate determinístico se duas bases tiverem distância idêntica
        idx_k = np.argsort(dists, kind="mergesort")[:k_eff]
        d_k = dists[idx_k]
        R_k = self.R_train_[idx_k]

        n_fam = R_k.shape[1]
        s_hat = np.full(n_fam, np.nan, dtype=float)

        for j in range(n_fam):
            r_col = R_k[:, j]
            validos = ~np.isnan(r_col)

            if not validos.any():
                #Nenhum dos k vizinhos observou a família -> fallback do treino
                s_hat[j] = self.fallback_treino_[j]
                continue

            w = self._calcular_pesos(d_k[validos])
            s_hat[j] = float(np.sum(w * r_col[validos]) / np.sum(w))

        escores = pd.Series(s_hat, index=self.familias_, dtype=float)

        if retornar_vizinhos:
            w_geral = self._calcular_pesos(d_k)
            df_viz = pd.DataFrame(
                {
                    "vizinho_id": [self.train_ids_[i] for i in idx_k],
                    "distancia": d_k,
                    "peso_relativo": w_geral / np.sum(w_geral),
                }
            )
            return escores, df_viz

        return escores    
        
def ordenar_familias_deterministico(
    escores_s_hat: pd.Series,
    desempate: pd.Series | None = None,
) -> list[str]:
    """Ordena famílias por s_hat crescente (menor = melhor), com NaN no fim e desempate fixo."""

    def _chave(familia: str) -> tuple[int, float, int, float, str]:
        val = float(escores_s_hat.loc[familia])
        is_nan = 1 if math.isnan(val) else 0
        val_ord = 0.0 if is_nan else round(val, 12)  # empate numérico = empate

        if desempate is not None and familia in desempate.index:
            tie_val = float(desempate.loc[familia])
            tie_nan = 1 if math.isnan(tie_val) else 0
            tie_ord = 0.0 if tie_nan else round(tie_val, 12)
        else:
            tie_nan = 1
            tie_ord = 0.0

        return (is_nan, val_ord, tie_nan, tie_ord, str(familia))

    return sorted(list(escores_s_hat.index), key=_chave)


def avaliar_predicao_base(
    y_true: pd.Series,
    s_pred: pd.Series,
    limiar_materialidade: float = 0.005,
    desempate: pd.Series | None = None,
) -> dict[str, float]:
    """Calcula todas as métricas com filtragem condicional."""
    familias_validas = y_true.dropna().index
    if len(familias_validas) == 0:
        raise ValueError("A base de teste não possui nenhuma família com desempenho válido.")

    #Registra se o 1º lugar irrestrito não existia na base de teste
    ordem_irrestrita = ordenar_familias_deterministico(s_pred, desempate=desempate)
    top1_irrestrito = ordem_irrestrita[0]
    foi_filtrada = 1.0 if pd.isna(y_true.loc[top1_irrestrito]) else 0.0

    #Filtragem condicional: restringe ranking às famílias efetivamente observadas no teste
    yt = y_true.loc[familias_validas].astype(float)
    sp = s_pred.reindex(familias_validas).astype(float)
    des = desempate.reindex(familias_validas).astype(float) if desempate is not None else None

    ordem = ordenar_familias_deterministico(sp, desempate=des)
    y_star = float(yt.max())

    #Top-1 e Arrependimento R_i
    y_top1 = float(yt.loc[ordem[0]])
    regret = max(0.0, y_star - y_top1)
    top1_estrito = 1.0 if math.isclose(regret, 0.0, abs_tol=1e-12, rel_tol=0.0) else 0.0
    top1_tol = 1.0 if regret <= (limiar_materialidade + 1e-12) else 0.0

    #Top-3 (orçamento de 3 famílias): Hit@3 estrito, Hit@3 tol e arrependimento R_i^(3)
    top3_fams = ordem[: min(3, len(ordem))]
    regrets_top3 = [max(0.0, y_star - float(yt.loc[f])) for f in top3_fams]
    regret_top3 = float(min(regrets_top3))
    hit3_estrito = 1.0 if math.isclose(regret_top3, 0.0, abs_tol=1e-12, rel_tol=0.0) else 0.0
    hit3_tol = 1.0 if regret_top3 <= (limiar_materialidade + 1e-12) else 0.0

    #Spearman: usa -sp porque em s_hat menor=melhor e em y_true maior=melhor
    pares_validos = yt.notna() & sp.notna()
    yt_sp = yt.loc[pares_validos]
    sp_sp = sp.loc[pares_validos]
    if len(yt_sp) < 2 or yt_sp.nunique() <= 1 or sp_sp.nunique() <= 1:
        rho = float("nan")
    else:
        rho = float(spearmanr(yt_sp.to_numpy(), -sp_sp.to_numpy()).statistic)

    return {
        "n_familias_validas": float(len(familias_validas)),
        "regret": regret,
        "top1_estrito": top1_estrito,
        "top1_tol": top1_tol,
        "hit3_estrito": hit3_estrito,
        "hit3_tol": hit3_tol,
        "regret_top3": regret_top3,
        "spearman": rho,
        "filtrada": foi_filtrada,
        "familia_top1": ordem[0],
        "ranking": "|".join(ordem),
    }


def avaliar_aleatorio_analitico(
    y_true: pd.Series,
    limiar_materialidade: float = 0.005,
) -> dict[str, float]:
    """Calcula a esperança matemática exata de um sorteio uniforme."""
    yt = y_true.dropna().astype(float)
    m_i = len(yt)
    if m_i == 0:
        raise ValueError("A base de teste não possui nenhuma família com desempenho válido.")

    vals_desc = np.sort(yt.to_numpy())[::-1]
    y_star = float(vals_desc[0])

    #Arrependimento esperado Top-1
    regret_esp = max(0.0, y_star - float(np.mean(vals_desc)))

    #Contagens de campeões estritos (c_i) e dentro da tolerância (c_tol)
    c_i = int(np.sum(np.isclose(vals_desc, y_star, atol=1e-12, rtol=0.0)))
    c_tol = int(np.sum((y_star - vals_desc) <= (limiar_materialidade + 1e-12)))

    top1_estrito_esp = c_i / m_i
    top1_tol_esp = c_tol / m_i

    #Esperança exata no Top-3 (sem reposição)
    if m_i <= 3:
        hit3_estrito_esp = 1.0
        hit3_tol_esp = 1.0
        regret_top3_esp = 0.0
    else:
        total_trios = math.comb(m_i, 3)
        hit3_estrito_esp = (
            1.0 if (m_i - c_i) < 3 else 1.0 - (math.comb(m_i - c_i, 3) / total_trios)
        )
        hit3_tol_esp = (
            1.0 if (m_i - c_tol) < 3 else 1.0 - (math.comb(m_i - c_tol, 3) / total_trios)
        )
        #Esperança exata de R_i^(3): a melhor entre 3 sorteadas é vals_desc[r] em exatamente C(m_i - 1 - r, 2) trios
        regret_top3_esp = (
            sum(
                max(0.0, y_star - float(vals_desc[r])) * math.comb(m_i - 1 - r, 2)
                for r in range(m_i - 2)
            )
            / total_trios
        )

    spearman_esp = float("nan") if c_i == m_i else 0.0

    return {
        "n_familias_validas": float(m_i),
        "regret": regret_esp,
        "top1_estrito": top1_estrito_esp,
        "top1_tol": top1_tol_esp,
        "hit3_estrito": hit3_estrito_esp,
        "hit3_tol": hit3_tol_esp,
        "regret_top3": regret_top3_esp,
        "spearman": spearman_esp,
        "filtrada": 0.0,
    }


def dispersao_aleatorio(Y: pd.DataFrame) -> list[float]:
    """[DP, mediana, P90] exatos do arrependimento do sorteio; cada (base, família) pesa 1/(N * m_i).
    DP/mediana/P90 das esperanças por base NÃO são os do recomendador aleatório.
    """
    regrets, pesos = [], []
    for _, linha in Y.iterrows():
        v = linha.dropna().to_numpy(dtype=float)
        regrets.append(v.max() - v)
        pesos.append(np.full(len(v), 1.0 / (len(Y) * len(v))))
    r, w = np.concatenate(regrets), np.concatenate(pesos)
    ordem = np.argsort(r, kind="mergesort")
    r, w = r[ordem], w[ordem]
    acum = np.cumsum(w)
    dp = float(np.sqrt(np.sum(w * (r - np.sum(w * r)) ** 2)))
    return [dp] + [float(r[min(np.searchsorted(acum, q - 1e-12), len(r) - 1)]) for q in (0.5, 0.9)]


def resumir_resultados(df_detalhado: pd.DataFrame) -> pd.DataFrame:
    """Agrega as métricas por método."""
    ordem_metodos = list(dict.fromkeys(df_detalhado["metodo"].tolist()))
    linhas = []

    for metodo in ordem_metodos:
        sub = df_detalhado[df_detalhado["metodo"] == metodo]
        regrets = sub["regret"].to_numpy(dtype=float)
        sp_validos = sub["spearman"].dropna().to_numpy(dtype=float)

        if len(sp_validos) > 0:
            sp_mediana = float(np.median(sp_validos))
            sp_iqr = float(np.percentile(sp_validos, 75) - np.percentile(sp_validos, 25))
        else:
            sp_mediana = float("nan")
            sp_iqr = float("nan")

        linhas.append(
            {
                "metodo": metodo,
                "n_bases": int(len(sub)),
                "regret_medio": float(np.mean(regrets)),
                "regret_dp": float(np.std(regrets, ddof=1)) if len(regrets) > 1 else 0.0,
                "regret_mediano": float(np.median(regrets)),
                "regret_p90": float(np.percentile(regrets, 90)),
                "top1_estrito": float(sub["top1_estrito"].mean()),
                "top1_tol": float(sub["top1_tol"].mean()),
                "hit3_estrito": float(sub["hit3_estrito"].mean()),
                "hit3_tol": float(sub["hit3_tol"].mean()),
                "regret_top3_medio": float(sub["regret_top3"].mean()),
                "spearman_mediana": sp_mediana,
                "spearman_iqr": sp_iqr,
                "spearman_n_validos": int(len(sp_validos)),
                "taxa_filtragem": float(sub["filtrada"].mean()),
            }
        )

    return pd.DataFrame(linhas)


def avaliar_lodo(
    X: pd.DataFrame,
    Y: pd.DataFrame,
    config: ConfigRecomendador | None = None,
    incluir_referencias: bool = True,
    grupos: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Executa o LODO completo sobre qualquer matriz X (bases x meta) e Y (bases x famílias)."""
    cfg = config or ConfigRecomendador()

    faltantes_em_X = set(Y.index) - set(X.index)
    if faltantes_em_X:
        raise ValueError(
            f"As seguintes bases de Y não existem em X: {sorted(faltantes_em_X)[:10]}"
        )

    X_alinhado = X.loc[Y.index]
    registros: list[dict[str, object]] = []

    for ds_id in Y.index:
        #Partição estrita da dobra i (1 base fora, N-1 bases no treino)
        #Com `grupos`, saem do treino todas as bases parentes da base de teste
        g = grupos or {}
        fora = [b for b in Y.index if g.get(b, b) == g.get(ds_id, ds_id)]
        X_train = X_alinhado.drop(index=fora)
        X_test = X_alinhado.loc[[ds_id]]
        Y_train = Y.drop(index=fora)
        y_test = Y.loc[ds_id]

        #Fit nas N-1 bases de treino
        prep = PreprocessadorDobra(cfg)
        X_train_proc = prep.fit_transform(X_train)
        X_test_proc = prep.transform(X_test)

        baseline = BaselineRankingMedio().fit(Y_train)
        s_baseline = baseline.predict_scores()

        if incluir_referencias:
            #Oráculo: passa -y_test para manter a convenção "menor s_hat = melhor"
            m_oraculo = avaliar_predicao_base(
                y_true=y_test,
                s_pred=-y_test,
                limiar_materialidade=cfg.limiar_materialidade,
                desempate=s_baseline,
            )
            registros.append({"dataset_id": ds_id, "metodo": "Oráculo", **m_oraculo})

            #Aleatório analítico (sem ruído de simulação)
            m_aleat = avaliar_aleatorio_analitico(
                y_true=y_test,
                limiar_materialidade=cfg.limiar_materialidade,
            )
            registros.append(
                {"dataset_id": ds_id, "metodo": "Aleatório (analítico)", **m_aleat}
            )

            #Baseline de ranking médio
            m_base = avaliar_predicao_base(
                y_true=y_test,
                s_pred=s_baseline,
                limiar_materialidade=cfg.limiar_materialidade,
                desempate=None,
            )
            registros.append(
                {"dataset_id": ds_id, "metodo": "Baseline (ranking médio)", **m_base}
            )

        #Grade fixa de k-NN (destacando o k confirmatório)
        for k in cfg.ks:
            knn = KNNRecomendador(
                k=k,
                metrica=cfg.metrica_distancia,
                ponderacao=cfg.ponderacao,
                eps=cfg.eps_distancia,
            ).fit(X_train_proc, Y_train)
            s_knn = knn.predict_one(X_test_proc[0])

            m_knn = avaliar_predicao_base(
                y_true=y_test,
                s_pred=s_knn,
                limiar_materialidade=cfg.limiar_materialidade,
                desempate=s_baseline,
            )
            rotulo = (
                f"k-NN (k={k}) [Confirmatório]"
                if k == cfg.k_confirmatorio
                else f"k-NN (k={k})"
            )
            registros.append({"dataset_id": ds_id, "metodo": rotulo, **m_knn})

    df_detalhado = pd.DataFrame(registros)
    df_resumo = resumir_resultados(df_detalhado)
    if incluir_referencias:
        linha = df_resumo["metodo"] == "Aleatório (analítico)"
        df_resumo.loc[linha, ["regret_dp", "regret_mediano", "regret_p90"]] = dispersao_aleatorio(Y)
    return df_detalhado, df_resumo


def formatar_tabela_markdown(df_resumo: pd.DataFrame) -> str:
    """Formata o resumo LODO em tabela Markdown pronta para envio à orientadora."""
    linhas = [
        "| Método | Regret Médio (±DP) | Mediana | P90 | Top-1 Estrito | Top-1 (≤ 0,005) | Hit@3 Estrito | Hit@3 (≤ 0,005) | R^(3) Médio | Spearman Med (IQR) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in df_resumo.iterrows():
        sp_str = (
            f"{r['spearman_mediana']:.3f} ({r['spearman_iqr']:.3f})"
            if not pd.isna(r["spearman_mediana"])
            else "NaN"
        )
        linhas.append(
            f"| {r['metodo']} "
            f"| {r['regret_medio']:.5f} (±{r['regret_dp']:.5f}) "
            f"| {r['regret_mediano']:.5f} "
            f"| {r['regret_p90']:.5f} "
            f"| {r['top1_estrito'] * 100:.1f}% "
            f"| {r['top1_tol'] * 100:.1f}% "
            f"| {r['hit3_estrito'] * 100:.1f}% "
            f"| {r['hit3_tol'] * 100:.1f}% "
            f"| {r['regret_top3_medio']:.5f} "
            f"| {sp_str} |"
        )
    return "\n".join(linhas)