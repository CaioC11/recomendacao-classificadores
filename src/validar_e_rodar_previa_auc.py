"""Executa a suíte de testes de sanidade/Zero-Leakage e gera a prévia LODO em AUC (45 x 17)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

#Permite rodar via `python scripts/validar_e_rodar_previa_auc.py` a partir da raiz do projeto
RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.recomendador import (
    BaselineRankingMedio,
    ConfigRecomendador,
    KNNRecomendador,
    PreprocessadorDobra,
    avaliar_aleatorio_analitico,
    avaliar_lodo,
    avaliar_predicao_base,
    calcular_postos_normalizados,
    formatar_tabela_markdown,
    ordenar_familias_deterministico,
)


# =============================================================================
# 1. SUÍTE DE TESTES DE SANIDADE E PROVA DE ZERO-LEAKAGE
# =============================================================================

def _gerar_dados_sinteticos(
    n_bases: int = 30,
    n_meta: int = 50,
    n_familias: int = 17,
    taxa_nan_Y: float = 0.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    ids = [f"ds_{i:02d}" for i in range(n_bases)]
    meta_cols = [f"mf_{j:02d}" for j in range(n_meta)]
    fam_cols = [f"fam_{j:02d}" for j in range(n_familias)]

    X_vals = rng.normal(loc=0.0, scale=10.0, size=(n_bases, n_meta))
    X_vals[rng.random(X_vals.shape) < 0.08] = np.nan
    X_vals[: int(n_bases * 0.45), 0] = np.nan  #>30% NaN (deve cair)
    X_vals[:, 1] = 7.0                          #variância zero (deve cair)
    X = pd.DataFrame(X_vals, index=ids, columns=meta_cols)

    Y_vals = rng.uniform(0.55, 0.99, size=(n_bases, n_familias))
    if taxa_nan_Y > 0.0:
        mask = rng.random(Y_vals.shape) < taxa_nan_Y
        for i in range(n_bases):
            if (~mask[i]).sum() < 4:
                mask[i, :4] = False
        Y_vals[mask] = np.nan
    Y = pd.DataFrame(Y_vals, index=ids, columns=fam_cols)
    return X, Y


def test_oraculo_perfeito() -> None:
    """Prova (a): Oráculo tem regret == 0.0, Top-1 == 1.0, Hit@3 == 1.0 e Spearman == +1.0."""
    for taxa_nan in (0.0, 0.20):
        X, Y = _gerar_dados_sinteticos(n_bases=25, n_meta=30, n_familias=17, taxa_nan_Y=taxa_nan)
        df_det, _ = avaliar_lodo(X, Y, config=ConfigRecomendador(ks=(5,)))
        df_or = df_det[df_det["metodo"] == "Oráculo"]

        assert np.allclose(df_or["regret"], 0.0, atol=1e-12)
        assert np.allclose(df_or["regret_top3"], 0.0, atol=1e-12)
        assert np.allclose(df_or["top1_estrito"], 1.0, atol=1e-12)
        assert np.allclose(df_or["top1_tol"], 1.0, atol=1e-12)
        assert np.allclose(df_or["hit3_estrito"], 1.0, atol=1e-12)
        assert np.allclose(df_or["hit3_tol"], 1.0, atol=1e-12)
        assert np.allclose(df_or["spearman"].dropna(), 1.0, atol=1e-12)


def test_baseline_reproduz_postos_normalizados() -> None:
    """Prova (b): Baseline reproduz exatamente os postos normalizados calculados em Y.drop(i)."""
    for taxa_nan in (0.0, 0.20):
        _, Y = _gerar_dados_sinteticos(n_bases=20, n_familias=22, taxa_nan_Y=taxa_nan, seed=7)
        for ds_id in Y.index[:10]:
            Y_tr = Y.drop(index=ds_id)
            base = BaselineRankingMedio().fit(Y_tr)
            esperado = calcular_postos_normalizados(Y_tr).mean(axis=0, skipna=True)
            assert np.allclose(
                base.predict_scores().to_numpy(),
                esperado.to_numpy(),
                atol=1e-12,
                equal_nan=True,
            )


def test_zero_leakage_perturbacao_X_e_Y() -> None:
    """Prova (c): perturbar X_i (* 1e9 ou NaN) e Y_i (* -100) não altera nada do treino."""
    X, Y = _gerar_dados_sinteticos(n_bases=30, n_meta=50, n_familias=17, seed=99)
    cfg = ConfigRecomendador(ks=(5,))

    for ds_id in (X.index[0], X.index[15], X.index[-1]):
        prep_orig = PreprocessadorDobra(cfg).fit(X.drop(index=ds_id))
        base_orig = BaselineRankingMedio().fit(Y.drop(index=ds_id))
        ordem_orig = ordenar_familias_deterministico(base_orig.predict_scores())

        #Perturbação 1: multiplicar X_i por 1e9
        X_p1 = X.copy()
        X_p1.loc[ds_id] = X_p1.loc[ds_id] * 1e9
        prep_p1 = PreprocessadorDobra(cfg).fit(X_p1.drop(index=ds_id))
        base_p1 = BaselineRankingMedio().fit(Y.drop(index=ds_id))

        assert prep_orig.selected_cols_ == prep_p1.selected_cols_
        assert np.array_equal(prep_orig.imputer_.statistics_, prep_p1.imputer_.statistics_)
        assert np.array_equal(prep_orig.scaler_.mean_, prep_p1.scaler_.mean_)
        assert np.array_equal(prep_orig.scaler_.scale_, prep_p1.scaler_.scale_)
        assert ordem_orig == ordenar_familias_deterministico(base_p1.predict_scores())

        #Perturbação 2: injetar NaN em 80% de X_i
        X_p2 = X.copy()
        X_p2.loc[ds_id, X.columns[:40]] = np.nan
        prep_p2 = PreprocessadorDobra(cfg).fit(X_p2.drop(index=ds_id))
        assert prep_orig.selected_cols_ == prep_p2.selected_cols_
        assert np.array_equal(prep_orig.scaler_.mean_, prep_p2.scaler_.mean_)

        #Perturbação 3: sabotar Y_i -> predições do k-NN permanecem idênticas bit a bit
        Y_p3 = Y.copy()
        Y_p3.loc[ds_id] = -100.0 * Y_p3.loc[ds_id].iloc[::-1].to_numpy()
        X_tr_proc = prep_orig.transform(X.drop(index=ds_id))
        X_te_proc = prep_orig.transform(X.loc[[ds_id]])

        pred_orig = KNNRecomendador(k=5).fit(X_tr_proc, Y.drop(index=ds_id)).predict_one(X_te_proc[0])
        pred_p3 = KNNRecomendador(k=5).fit(X_tr_proc, Y_p3.drop(index=ds_id)).predict_one(X_te_proc[0])
        assert np.array_equal(pred_orig.to_numpy(), pred_p3.to_numpy())


def test_aleatorio_analitico_contra_monte_carlo() -> None:
    """Confere todas as esperanças exatas do Aleatório contra 30.000 permutações."""
    rng = np.random.default_rng(123)
    y = pd.Series(rng.uniform(0.60, 0.96, size=17), index=[f"f{j}" for j in range(17)])
    analitico = avaliar_aleatorio_analitico(y, limiar_materialidade=0.005)

    assert np.isclose(analitico["top1_estrito"], 1.0 / 17.0, atol=1e-12)
    assert np.isclose(analitico["hit3_estrito"], 3.0 / 17.0, atol=1e-12)

    vals = y.to_numpy()
    y_star = vals.max()
    regrets, r3s, t1s, t1_tols, h3s, h3_tols = [], [], [], [], [], []
    for _ in range(30_000):
        perm = rng.permutation(len(vals))
        r1 = y_star - vals[perm[0]]
        r3 = y_star - vals[perm[:3]].max()
        regrets.append(r1)
        r3s.append(r3)
        t1s.append(1.0 if np.isclose(r1, 0.0) else 0.0)
        t1_tols.append(1.0 if r1 <= 0.005 else 0.0)
        h3s.append(1.0 if np.isclose(r3, 0.0) else 0.0)
        h3_tols.append(1.0 if r3 <= 0.005 else 0.0)

    assert abs(analitico["regret"] - np.mean(regrets)) < 0.003
    assert abs(analitico["regret_top3"] - np.mean(r3s)) < 0.003
    assert abs(analitico["top1_estrito"] - np.mean(t1s)) < 0.01
    assert abs(analitico["top1_tol"] - np.mean(t1_tols)) < 0.01
    assert abs(analitico["hit3_estrito"] - np.mean(h3s)) < 0.01
    assert abs(analitico["hit3_tol"] - np.mean(h3_tols)) < 0.01


def test_faltantes_fallback_e_taxa_filtragem() -> None:
    """Valida Seção 16.4: fallback quando todos os vizinhos são NaN e registro da taxa de filtragem."""
    y_true = pd.Series({"f0": np.nan, "f1": 0.90, "f2": 0.80, "f3": 0.70})
    #s_pred coloca f0 em 1º lugar (0.05), mas f0 é NaN em y_true -> deve filtrar e escolher f1
    s_pred = pd.Series({"f0": 0.05, "f1": 0.20, "f2": 0.50, "f3": 0.80})
    m = avaliar_predicao_base(y_true, s_pred, limiar_materialidade=0.005)

    assert m["filtrada"] == 1.0
    assert m["regret"] == 0.0
    assert m["top1_estrito"] == 1.0
    assert np.isclose(m["spearman"], 1.0, atol=1e-12)


def test_lodo_sem_vazamento() -> None:
    """Testa o próprio avaliar_lodo: Y_i não muda a recomendação de i; X_i não entra no fit."""
    X, Y = _gerar_dados_sinteticos(n_bases=20, n_meta=15, n_familias=8, seed=3)
    cfg = ConfigRecomendador()
    refs = ("Oráculo", "Aleatório (analítico)")

    vistos: list[set] = []
    fit_original = PreprocessadorDobra.fit

    def fit_espiao(self, X_train):
        vistos.append(set(X_train.index))
        return fit_original(self, X_train)

    PreprocessadorDobra.fit = fit_espiao
    try:
        ref, _ = avaliar_lodo(X, Y, config=cfg)
    finally:
        PreprocessadorDobra.fit = fit_original

    assert len(vistos) == len(Y)
    for ds_id, treino in zip(Y.index, vistos):
        assert treino == set(Y.index) - {ds_id}

    def rankings(df, ds_id):
        sel = df[(df["dataset_id"] == ds_id) & ~df["metodo"].isin(refs)]
        return sel["ranking"].tolist()

    for ds_id in Y.index:
        Y_sab = Y.copy()
        Y_sab.loc[ds_id] = Y.loc[ds_id].to_numpy()[::-1]
        alt, _ = avaliar_lodo(X, Y_sab, config=cfg)
        assert rankings(ref, ds_id) == rankings(alt, ds_id), f"Y de {ds_id} vazou"


def test_knn_fallback_e_nan_nos_vizinhos() -> None:
    """Seção 16.4: ignora vizinho NaN; sem nenhum vizinho válido usa a média do treino."""
    X_tr = np.array([[0.0], [1.0], [10.0]])
    Y_tr = pd.DataFrame(
        {"f0": [0.9, 0.8, 0.5], "f1": [np.nan, 0.7, 0.6], "f2": [np.nan, np.nan, 0.9]},
        index=["a", "b", "c"],
    )
    s = KNNRecomendador(k=2).fit(X_tr, Y_tr).predict_one(np.array([0.0]))
    postos = calcular_postos_normalizados(Y_tr)
    assert np.isclose(s["f1"], postos.loc["b", "f1"])  # só o vizinho b observou f1
    assert np.isclose(s["f2"], postos["f2"].mean())    # fallback do treino
    assert np.isfinite(s).all()                        # distância zero não quebra


def rodar_suite_testes() -> None:
    testes = [
        test_oraculo_perfeito,
        test_baseline_reproduz_postos_normalizados,
        test_zero_leakage_perturbacao_X_e_Y,
        test_aleatorio_analitico_contra_monte_carlo,
        test_faltantes_fallback_e_taxa_filtragem,
        test_lodo_sem_vazamento,
        test_knn_fallback_e_nan_nos_vizinhos,
    ]
    print("=== EXECUTANDO SUÍTE DE TESTES DE SANIDADE E ZERO-LEAKAGE ===")
    for fn in testes:
        fn()
        print(f"  [PASS] {fn.__name__}")
    print("Todos os testes passaram!\n")


# =============================================================================
# 2. PRÉVIA EM AUC NO NÚCLEO PRINCIPAL (45 x 17) PARA A ORIENTADORA
# =============================================================================

def _carregar_dados_reais(
    caminho_auc: Path,
    caminho_meta: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    Y = pd.read_parquet(caminho_auc)
    X_raw = pd.read_csv(caminho_meta, index_col=0)

    #Normaliza índices como string para garantir alinhamento exato
    Y.index = Y.index.astype(str)
    X_raw.index = X_raw.index.astype(str)

    #Remove identificadores numéricos e mantém apenas as 72 metacaracterísticas
    cols_id = ["did", "dataset_id", "task_id"]
    X = X_raw.drop(columns=cols_id, errors="ignore").select_dtypes(include="number")
    assert X.shape[1] == 72, f"Esperado 72 metacaracterísticas (Seção 16.2), encontrado {X.shape[1]}"
    return X, Y


def main() -> None:
    #Roda todos os testes antes de encostar nos dados reais
    rodar_suite_testes()

    #Carrega dados reais do Bloco 1
    caminho_auc = RAIZ / "data/tabelas/nucleo_sub3_sem_fracas.parquet"
    caminho_meta = RAIZ / "data/metacaracteristicas.csv"
    saida_dir = RAIZ / "results/previa_auc_45x17"

    X, Y = _carregar_dados_reais(caminho_auc, caminho_meta)
    print(f"Matriz Y (AUC): {Y.shape[0]} bases x {Y.shape[1]} famílias | NaNs: {int(Y.isna().sum().sum())}")
    print(f"Matriz X (Meta): {X.shape[0]} bases x {X.shape[1]} metacaracterísticas numéricas")

    #Executa LODO com a configuração confirmatória congelada na Seção 16
    cfg = ConfigRecomendador()
    df_detalhado, df_resumo = avaliar_lodo(X=X, Y=Y, config=cfg, incluir_referencias=True)

    #Invariantes finais nos dados reais
    assert df_detalhado.loc[df_detalhado["metodo"] == "Oráculo", "regret"].max() <= 1e-12
    assert (df_detalhado["top1_estrito"] <= df_detalhado["top1_tol"] + 1e-12).all()
    assert (df_detalhado["regret_top3"] <= df_detalhado["regret"] + 1e-12).all()

    #Formata e salva arquivos
    tabela_md = formatar_tabela_markdown(df_resumo)
    saida_dir.mkdir(parents=True, exist_ok=True)
    df_detalhado.to_csv(saida_dir / "lodo_detalhado_45x17.csv", index=False)
    df_resumo.to_csv(saida_dir / "lodo_resumo_45x17.csv", index=False)
    (saida_dir / "lodo_resumo_45x17.md").write_text(tabela_md + "\n", encoding="utf-8")

    print("\n=== PRÉVIA EM AUC — NÚCLEO PRINCIPAL (45 x 17) ===\n")
    print(tabela_md)
    print(f"\nArquivos salvos em: {saida_dir}")


if __name__ == "__main__":
    main()