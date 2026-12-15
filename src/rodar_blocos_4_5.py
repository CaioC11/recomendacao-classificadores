"""Blocos 4 e 5: sensibilidades, comparação AUC x acurácia e figuras (decisions.md, Seção 16).

Uso: python src/rodar_blocos_4_5.py
Somente o confronto principal (núcleo 45 x 17, k=5) recebe p-valor (16.6).
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "src"))

from src.recomendador import (ConfigRecomendador, KNNRecomendador, PreprocessadorDobra,
                              avaliar_lodo, dispersao_aleatorio, resumir_resultados)
from validar_e_rodar_previa_auc import _carregar_dados_reais
from rodar_inferencia import ALEATORIO, BASELINE, PRINCIPAL, B, SEED, comparar, placar
from rodar_logo_auc import GRUPOS

SAIDA = RAIZ / "results/blocos_4_5"
METRICAS = {"AUC": "tabelas", "Acurácia": "tabelas_acuracia"}
PADRAO = ConfigRecomendador()

#Cenário: (rótulo, tabela, configuração, grupos)
CENARIOS = {
    "principal": ("Principal (45×17)", "nucleo_sub3_sem_fracas", PADRAO, None),
    "58x22": ("58×22", "tab_sub3_sem_fracas", PADRAO, None),
    "60x22": ("60×22", "tab_sub3", PADRAO, None),
    "tab_med": ("Mediana (60×22)", "tab_med", PADRAO, None),
    "tab_max": ("Máximo (60×22)", "tab_max", PADRAO, None),
    "sem_limpeza": ("Sem limpeza (60×22)", "tab_sub3_sem_limpeza", PADRAO, None),
    "euclidiana": ("Euclidiana", "nucleo_sub3_sem_fracas",
                   ConfigRecomendador(metrica_distancia="euclidean"), None),
    "uniforme": ("Pesos uniformes", "nucleo_sub3_sem_fracas",
                 ConfigRecomendador(ponderacao="uniforme"), None),
    "knn_imputer": ("KNNImputer", "nucleo_sub3_sem_fracas",
                    ConfigRecomendador(imputacao="knn"), None),
    "power": ("PowerTransformer", "nucleo_sub3_sem_fracas",
              ConfigRecomendador(usar_power_transformer=True), None),
    "logo": ("Leave-one-group-out", "nucleo_sub3_sem_fracas", PADRAO, GRUPOS),
}
CORES = {"knn": "#1f5a99", "base": "#e08a1e", "aleat": "#9a9a9a", "ruim": "#b5432f"}
VIRGULA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def salvar(df: pd.DataFrame, nome: str) -> None:
    df.to_csv(SAIDA / "tabelas" / f"{nome}.csv", index=False)


def salvar_fig(fig, nome: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(SAIDA / "figuras" / f"{nome}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def ic_media(v: np.ndarray) -> tuple[float, float, float]:
    idx = np.random.default_rng(SEED).integers(0, len(v), size=(B, len(v)))
    lo, hi = np.percentile(v[idx].mean(axis=1), [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def diferencas(det: pd.DataFrame) -> pd.Series:
    r = det[det["metodo"].isin([PRINCIPAL, BASELINE])].pivot(
        index="dataset_id", columns="metodo", values="regret")
    return (r[PRINCIPAL] - r[BASELINE]).round(12)


def contar_fallback(X: pd.DataFrame, Y: pd.DataFrame, cfg: ConfigRecomendador) -> pd.DataFrame:
    """Famílias observadas na base de teste que nenhum dos k=5 vizinhos observou (16.4)."""
    linhas = []
    for ds in Y.index:
        X_tr, Y_tr = X.drop(index=ds), Y.drop(index=ds)
        prep = PreprocessadorDobra(cfg).fit(X_tr)
        knn = KNNRecomendador(5, cfg.metrica_distancia, cfg.ponderacao, cfg.eps_distancia)
        knn.fit(prep.transform(X_tr), Y_tr)
        x = prep.transform(X.loc[[ds]])[0]
        viz = np.argsort(knn._calcular_distancias(x), kind="mergesort")[:5]
        sem_apoio = Y_tr.iloc[viz].isna().all() & Y.loc[ds].notna()
        linhas.append({"dataset_id": ds, "familias_em_fallback": int(sem_apoio.sum())})
    return pd.DataFrame(linhas)


def montar_estratos(Y, X, so_sklearn: set) -> dict:
    binaria = X.loc[Y.index, "nr_class"] == 2
    estratos = {"total": Y.index, "binarias": Y.index[binaria], "multiclasse": Y.index[~binaria]}
    if Y.shape[1] == 22:
        tardia = Y.index.isin(so_sklearn)
        estratos["completas"] = Y.index[~tardia]
        estratos["so_sklearn"] = Y.index[tardia]
    return estratos


def rodar_cenarios() -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    detalhes, comparacoes, resumos, fallbacks = {}, [], [], []
    for metrica, pasta in METRICAS.items():
        nucleo = pd.read_parquet(RAIZ / f"data/{pasta}/nucleo_sub3.parquet").index.astype(str)
        todas = pd.read_parquet(RAIZ / f"data/{pasta}/tab_sub3.parquet").index.astype(str)
        so_sklearn = set(todas) - set(nucleo)  # as 14 bases tardias
        assert len(so_sklearn) == 14
        for chave, (rotulo, tabela, cfg, grupos) in CENARIOS.items():
            print(f"rodando {metrica}: {rotulo}", flush=True)
            X, Y = _carregar_dados_reais(RAIZ / f"data/{pasta}/{tabela}.parquet",
                                         RAIZ / "data/metacaracteristicas.csv")
            X = X.loc[Y.index]
            det, _ = avaliar_lodo(X, Y, config=cfg, grupos=grupos)
            detalhes[metrica, chave] = det
            det.to_csv(SAIDA / "detalhado" / f"{chave}_{'auc' if metrica == 'AUC' else 'acuracia'}.csv",
                       index=False)
            if Y.isna().any().any():
                f = contar_fallback(X, Y, cfg)
                f.insert(0, "cenario", chave)
                f.insert(0, "metrica", metrica)
                fallbacks.append(f)
            for estrato, ids in montar_estratos(Y, X, so_sklearn).items():
                sub = det[det["dataset_id"].isin(ids)]
                info = {"metrica": metrica, "cenario": chave, "rotulo": rotulo,
                        "estrato": estrato}
                res = resumir_resultados(sub)
                res.loc[res["metodo"] == ALEATORIO,
                        ["regret_dp", "regret_mediano", "regret_p90"]] = dispersao_aleatorio(Y.loc[ids])
                resumos.append(res.assign(**info))
                comparacoes.append(pd.DataFrame(comparar(sub)).assign(**info, n_bases=len(ids)))
    comp = pd.concat(comparacoes, ignore_index=True)
    res = pd.concat(resumos, ignore_index=True)
    fb = pd.concat(fallbacks, ignore_index=True)
    salvar(comp, "comparacoes_knn_vs_baseline")
    salvar(res, "resumo_metricas")
    salvar(fb, "fallback_por_base")
    return detalhes, comp, res, fb


def tabela_sintese(comp: pd.DataFrame, detalhes: dict) -> pd.DataFrame:
    linhas = []
    for chave, (rotulo, *_) in CENARIOS.items():
        linha = {"cenario": rotulo}
        for metrica in METRICAS:
            c = comp[(comp["cenario"] == chave) & (comp["metrica"] == metrica)
                     & (comp["estrato"] == "total") & (comp["metodo"] == PRINCIPAL)
                     & (comp["medida"] == "regret_media")].iloc[0]
            linha[f"{metrica}_dif_media"] = c["diferenca"]
            linha[f"{metrica}_ic95_inf"] = c["ic95_inf"]
            linha[f"{metrica}_ic95_sup"] = c["ic95_sup"]
            linha[f"{metrica}_v_e_d"] = c["placar_v_e_d"]
            if chave == "principal":
                d = diferencas(detalhes[metrica, chave]).to_numpy()
                linha[f"{metrica}_p_wilcoxon"] = wilcoxon(d, zero_method="wilcox").pvalue
        linhas.append(linha)
    t = pd.DataFrame(linhas)
    salvar(t, "sintese_auc_vs_acuracia")
    return t


def criterio_limpeza(detalhes: dict) -> pd.DataFrame:
    """Critério da Seção 16.8 para a análise exploratória de limiares."""
    linhas = []
    for metrica in METRICAS:
        com = diferencas(detalhes[metrica, "60x22"])
        sem = diferencas(detalhes[metrica, "sem_limpeza"]).loc[com.index]
        delta = ic_media((sem - com).to_numpy().round(12))
        ics = {n: ic_media(v.to_numpy()) for n, v in (("com", com), ("sem", sem))}
        zero = {n: lo <= 0 <= hi for n, (_, lo, hi) in ics.items()}
        a = not (delta[1] <= 0 <= delta[2])
        b = zero["com"] != zero["sem"]
        linhas.append({"metrica": metrica, "delta_medio": delta[0], "delta_ic_inf": delta[1],
                       "delta_ic_sup": delta[2], "d_com": ics["com"][0], "d_sem": ics["sem"][0],
                       "criterio_a": a, "criterio_b": b, "aciona_analise": a or b})
    t = pd.DataFrame(linhas)
    salvar(t, "criterio_limpeza_16_8")
    return t


def concordancia() -> pd.DataFrame:
    """Spearman por base entre os rankings de AUC e de acurácia."""
    meta = pd.read_csv(RAIZ / "data/metacaracteristicas.csv").set_index("tid")
    meta.index = meta.index.astype(str)
    linhas = []
    for recorte, tabela in (("60 bases (22 famílias)", "tab_sub3"),
                            ("45 bases (17 famílias)", "nucleo_sub3_sem_fracas")):
        auc, acc = (pd.read_parquet(RAIZ / f"data/{p}/{tabela}.parquet") for p in METRICAS.values())
        for t in (auc, acc):
            t.index = t.index.astype(str)
        for ds in auc.index:
            a, c = auc.loc[ds].dropna(), acc.loc[ds].dropna()
            fam = a.index.intersection(c.index)
            m = meta.loc[ds]
            linhas.append({
                "recorte": recorte, "dataset_id": ds, "nome": m["name"],
                "tipo": "binária" if m["nr_class"] == 2 else "multiclasse",
                "n_familias": len(fam),
                "spearman": spearmanr(a[fam].round(12), c[fam].round(12)).statistic,
                # 1 = classes equilibradas; perto de 0 = muito desbalanceada
                "entropia_normalizada": m["class_ent"] / np.log2(m["nr_class"]),
                "amplitude_auc": a[fam].max() - a[fam].min(),
                "amplitude_acuracia": c[fam].max() - c[fam].min(),
                "melhor_auc": a[fam].idxmax(), "melhor_acuracia": c[fam].idxmax(),
            })
    t = pd.DataFrame(linhas)
    salvar(t, "concordancia_auc_acuracia")
    return t


def figuras(detalhes, comp, res, conc) -> None:
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    nomes = conc.drop_duplicates("dataset_id").set_index("dataset_id")["nome"]

    # Diferença de arrependimento por base
    ref = diferencas(detalhes["AUC", "principal"]).sort_values()
    fig, eixos = plt.subplots(1, 2, figsize=(10, 9), sharey=True)
    for ax, metrica in zip(eixos, METRICAS):
        d = diferencas(detalhes[metrica, "principal"]).loc[ref.index]
        ax.barh(range(len(d)), d, color=[CORES["knn"] if v < 0 else CORES["ruim"] for v in d])
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(metrica)
        ax.set_xlabel("k-NN (k=5) menos baseline\n(negativo = k-NN melhor)")
        ax.xaxis.set_major_formatter(VIRGULA)
    eixos[0].set_yticks(range(len(ref)), [nomes[i][:28] for i in ref.index], fontsize=7)
    fig.suptitle("Diferença de arrependimento por base")
    salvar_fig(fig, "1_arrependimento_por_base")

    #Efeito de k
    fig, eixos = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for ax, metrica in zip(eixos, METRICAS):
        det = detalhes[metrica, "principal"]
        ks = PADRAO.ks
        pontos = []
        for k in ks:
            rotulo = f"k-NN (k={k})" + (" [Confirmatório]" if k == 5 else "")
            pontos.append(ic_media(det.loc[det["metodo"] == rotulo, "regret"].to_numpy()))
        media, lo, hi = map(np.array, zip(*pontos))
        ax.errorbar(ks, media, yerr=[media - lo, hi - media], fmt="o-", color=CORES["knn"],
                    capsize=3, label="k-NN (IC 95%)")
        for nome, cor, rot, estilo in ((BASELINE, CORES["base"], "Baseline", "--"),
                                       (ALEATORIO, CORES["aleat"], "Aleatório", ":")):
            ax.axhline(det.loc[det["metodo"] == nome, "regret"].mean(), color=cor, ls=estilo,
                       label=rot)
        ax.set(title=metrica, xlabel="k", ylabel="Arrependimento médio", xticks=ks)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(VIRGULA)
    eixos[0].legend(frameon=False)
    salvar_fig(fig, "2_efeito_de_k")

    #Acertos
    medidas = {"top1_estrito": "Top-1 estrito", "top1_tol": "Top-1 (≤ 0,005)",
               "hit3_estrito": "Hit@3 estrito", "hit3_tol": "Hit@3 (≤ 0,005)"}
    fig, eixos = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, metrica in zip(eixos, METRICAS):
        base = res[(res["metrica"] == metrica) & (res["cenario"] == "principal")
                   & (res["estrato"] == "total")].set_index("metodo")
        for j, (nome, cor, rot) in enumerate(((PRINCIPAL, CORES["knn"], "k-NN (k=5)"),
                                              (BASELINE, CORES["base"], "Baseline"),
                                              (ALEATORIO, CORES["aleat"], "Aleatório"))):
            ax.bar(np.arange(4) + (j - 1) * 0.27, 100 * base.loc[nome, list(medidas)].astype(float),
                   0.27, color=cor, label=rot)
        ax.set_xticks(range(4), list(medidas.values()), rotation=20)
        ax.set_title(metrica)
    eixos[0].set_ylabel("Bases (%)")
    eixos[1].legend(frameon=False, loc="upper left")
    salvar_fig(fig, "3_acertos")

    #Painel de sensibilidades (inclui 45x17 sem limpeza da Seção 16.9)
    lim45 = pd.read_csv(RAIZ / "results/limpeza_45x17/limpeza_45x17.csv")
    ordem = ["principal", "sem_limpeza_45"] + [k for k in CENARIOS if k != "principal"]
    rotulos = ["Principal (45×17)", "Sem limpeza (45×17)"] + [v[0] for k, v in CENARIOS.items() if k != "principal"]
    fig, eixos = plt.subplots(1, 2, figsize=(10, 5.1), sharey=True, sharex=True)
    for ax, metrica in zip(eixos, METRICAS):
        c = comp[(comp["metrica"] == metrica) & (comp["estrato"] == "total")
                 & (comp["metodo"] == PRINCIPAL) & (comp["medida"] == "regret_media")]
        c = c.set_index("cenario")[["diferenca", "ic95_inf", "ic95_sup"]]
        s45 = lim45[(lim45["metrica"] == metrica) & (lim45["versao"] == "sem")].iloc[0]
        c.loc["sem_limpeza_45"] = [s45["dif_media"], s45["ic95_inf"], s45["ic95_sup"]]
        c = c.loc[ordem]
        for y, (chave, l) in enumerate(c.iterrows()):
            ax.errorbar(l["diferenca"], y,
                        xerr=[[l["diferenca"] - l["ic95_inf"]], [l["ic95_sup"] - l["diferenca"]]],
                        fmt="D" if chave == "principal" else "o", capsize=3,
                        color=CORES["knn"] if chave == "principal" else "#555555")
        ax.axvline(0, color="black", lw=0.8, ls="--")
        ax.set(title=metrica, xlabel="Diferença média (k-NN − baseline), IC 95%")
        ax.xaxis.set_major_formatter(VIRGULA)
        ax.tick_params(axis="x", rotation=45)
    eixos[0].set_yticks(range(len(ordem)), rotulos)
    eixos[0].invert_yaxis()
    salvar_fig(fig, "4_sensibilidades")

    #Concordância AUC x acurácia
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    rng = np.random.default_rng(SEED)
    for ax, (recorte, g) in zip(eixos, conc.groupby("recorte", sort=True)):
        tipos = ["binária", "multiclasse"]
        ax.boxplot([g.loc[g["tipo"] == t, "spearman"].dropna() for t in tipos],
                   positions=[0, 1], showfliers=False)
        xs = g["tipo"].map({"binária": 0, "multiclasse": 1}) + rng.uniform(-0.12, 0.12, len(g))
        ax.scatter(xs, g["spearman"], s=12, color=CORES["knn"], alpha=0.6)
        piores = g.nsmallest(5, "spearman")
        for n, (i, l) in enumerate(piores.iterrows()):
            ax.annotate(str(n + 1), (xs[i], l["spearman"]), color=CORES["ruim"],
                        xytext=(4, 2), textcoords="offset points")
        legenda = "\n".join(f"{n + 1}. {nome[:26]}" for n, nome in enumerate(piores["nome"]))
        ax.text(0.5, -0.12, legenda, transform=ax.transAxes, va="top", ha="center", fontsize=8)
        ax.set_xticks([0, 1], tipos)
        ax.set_title(recorte)
        ax.yaxis.set_major_formatter(VIRGULA)
    eixos[0].set_ylabel("Spearman (AUC × acurácia)")
    salvar_fig(fig, "5_concordancia")


def main() -> None:
    for sub in ("tabelas", "figuras", "detalhado"):
        (SAIDA / sub).mkdir(parents=True, exist_ok=True)
    detalhes, comp, res, fb = rodar_cenarios()
    sintese = tabela_sintese(comp, detalhes)
    criterio = criterio_limpeza(detalhes)
    conc = concordancia()
    figuras(detalhes, comp, res, conc)

    fmt = {"index": False, "float_format": "{:.5f}".format, "na_rep": "-"}
    for metrica in METRICAS:
        cols = ["cenario"] + [c for c in sintese.columns if c.startswith(metrica + "_")]
        t = sintese[cols].rename(columns=lambda c: c.replace(metrica + "_", ""))
        print(f"\n=== {metrica}: k-NN (k=5) menos baseline, arrependimento médio ===")
        print(t.to_string(**fmt))

    taxa = res[(res["metodo"] == PRINCIPAL) & res["cenario"].isin(["58x22", "60x22"])
               & res["estrato"].isin(["total", "completas", "so_sklearn"])]
    print("\n=== Taxa de filtragem (k=5) ===")
    print(taxa[["metrica", "cenario", "estrato", "n_bases", "taxa_filtragem"]].to_string(**fmt))
    print("\n=== Fallback: bases com ao menos 1 família sem vizinho que a observou ===")
    print(fb.assign(tem=fb["familias_em_fallback"] > 0)
          .groupby(["metrica", "cenario"], sort=False)["tem"].sum().to_string())
    print("\n=== Critério 16.8 (limpeza) ===")
    print(criterio.to_string(**fmt))
    print("\n=== Spearman AUC x acurácia (mediana, mínimo) ===")
    print(conc.groupby(["recorte", "tipo"])["spearman"].agg(["size", "median", "min"]).to_string())
    print(f"\nTabelas, figuras e detalhes em: {SAIDA}")


if __name__ == "__main__":
    main()
