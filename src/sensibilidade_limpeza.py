"""Análise de limiares da regra de limpeza (decisions.md, 16.10). Exploratória, sem p-valor.

Reaplica a regra v3 (notebook 01, células 31, 32, 34 e 35) aos runs brutos de AUC com um
parâmetro alterado por vez. Na acurácia, removem-se os mesmos run_id (Seção 16.1).
Uso: python src/sensibilidade_limpeza.py
Antes de qualquer variante, a réplica da v3 precisa reproduzir exatamente os dados atuais.
"""

from pathlib import Path
import argparse
import re
import sys

import numpy as np
import pandas as pd
from scipy.special import comb

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "src"))

from src.recomendador import avaliar_lodo
from validar_e_rodar_previa_auc import _carregar_dados_reais
from rodar_inferencia import placar
from rodar_blocos_4_5 import PADRAO, diferencas, ic_media

T, R, F, V = "task_id", "run_id", "flow_id", "value"
LIM = 0.005
TOLERANCIA = 0.0005
TASK_FORA_DA_2A_PASSADA = 3560  # notebook 01, célula 35

# nome: (janela_inferior, janela_superior, repeticao_minima, fracao_minima_da_task)
VARIANTES = {
    "v3 (referência)": (0.47, 0.53, 200, 0.005),
    "janela 0,49-0,51": (0.49, 0.51, 200, 0.005),
    "janela 0,45-0,55": (0.45, 0.55, 200, 0.005),
    "repetição ≥ 500 e 1%": (0.47, 0.53, 500, 0.01),
    "repetição ≥ 100 e 0,25%": (0.47, 0.53, 100, 0.0025),
}
SO_EXATO = "só AUC = 0,5"
SEM_LIMPEZA = "sem limpeza"


# ---------------------------------------------------------------- regra de limpeza
def _picos(sub: pd.DataFrame, lo, hi, casas, n_min, frac_min) -> pd.DataFrame:
    n_task = sub.groupby(T).size()
    cand = sub[(sub[V] >= lo) & (sub[V] <= hi)].assign(_v=lambda x: x[V].round(casas))
    cnt = cand.groupby([T, "_v"]).size().rename("n").reset_index()
    cnt["frac"] = cnt["n"] / cnt[T].map(n_task)
    return cnt[(cnt["n"] >= n_min) & (cnt["frac"] >= frac_min)]


def _marcar(sub: pd.DataFrame, picos: pd.DataFrame) -> np.ndarray:
    mask = np.zeros(len(sub), dtype=bool)
    tarefas, valores = sub[T].to_numpy(), sub[V].to_numpy()
    for t, g in picos.groupby(T):
        idx = np.flatnonzero(tarefas == t)
        m = np.zeros(len(idx), dtype=bool)
        for c in g["_v"]:
            m |= np.abs(valores[idx] - c) <= TOLERANCIA
        mask[idx] = m
    return mask


def aplicar_regra(raw: pd.DataFrame, lo, hi, n_min, frac_min) -> pd.DataFrame:
    """Regra v3: 1ª passada (4 casas) mais AUC == 0,5; 2ª passada (3 casas)."""
    m1 = _marcar(raw, _picos(raw, lo, hi, 4, n_min, frac_min)) | (raw[V].to_numpy() == 0.5)
    d2 = raw[~m1]
    m3 = _marcar(d2, _picos(d2, lo, hi, 3, n_min, frac_min))
    m3 &= d2[T].to_numpy() != TASK_FORA_DA_2A_PASSADA
    return d2[~m3]


def limpar(raw: pd.DataFrame, nome: str) -> pd.DataFrame:
    if nome == SEM_LIMPEZA:
        return raw
    if nome == SO_EXATO:
        return raw[raw[V] != 0.5]
    return aplicar_regra(raw, *VARIANTES[nome])


# ---------------------------------------------------------------- famílias e tabelas
BUSCAS = {"RandomizedSearchCV", "GridSearchCV", "HalvingRandomSearchCV", "HalvingGridSearchCV"}
WRAP_BUSCA = {"filteredclassifier", "multisearch", "multischeme"}


def _split_top(s):
    partes, depth, cur = [], 0, ""
    for ch in s:
        depth += (ch == "(") - (ch == ")")
        if ch == "," and depth == 0:
            partes.append(cur)
            cur = ""
        else:
            cur += ch
    partes.append(cur)
    return partes


def _familia_sk(s):
    s = re.sub(r"\(\d+\)$", "", s)
    head = s.split("(")[0]
    cls = head.split(".")[-1]
    args = s[len(head) + 1:-1] if "(" in s else ""
    try:
        if cls in BUSCAS:
            return _familia_sk(_split_top(args)[0].split("=", 1)[1])
        if cls == "Pipeline":
            return _familia_sk(_split_top(args)[-1].split("=", 1)[1])
    except IndexError:
        pass
    return cls.replace("FKC_EigenPro", "FKCEigenPro")


def _familia_weka(nome):
    n = re.sub(r"^weka\.", "", nome)
    n = re.sub(r"\(\d+\)$", "", n).rstrip(")").split(".")[-1].lower()
    toks = [t for t in n.split("_") if t]
    while toks and toks[0] in WRAP_BUSCA and len(toks) > 1:
        toks = toks[1:]
    return toks[0]


def familia_por_flow(flows: pd.DataFrame) -> pd.Series:
    """Mesmo mapeamento do notebook 03, aplicado uma vez por flow."""
    d = flows.copy()
    d["biblioteca"] = d["flow_name"].str.extract(r"^([A-Za-z0-9_]+)\.")[0]
    d["familia"] = pd.Series([None] * len(d), index=d.index, dtype=object)
    sk = d["biblioteca"].eq("sklearn")
    d.loc[sk, "familia"] = ("sklearn:" + d.loc[sk, "flow_name"].map(_familia_sk)).astype(object)
    mlr = d["biblioteca"].eq("mlr")
    d.loc[mlr, "familia"] = ("mlr:" + (d.loc[mlr, "flow_name"]
        .str.replace(r"^mlr\.classif\.", "", regex=True)
        .str.replace(r"\(\d+\)$", "", regex=True)
        .str.replace(r"\.(preproc|imputed|tuned)", "", regex=True)
        .str.replace(r"\.dummied$", "", regex=True))).astype(object)
    wk = d["biblioteca"].eq("weka") | (
        d["biblioteca"].isna() & ~d["flow_name"].str.startswith("automlbenchmark_"))
    d.loc[wk, "familia"] = ("weka:" + d.loc[wk, "flow_name"].map(_familia_weka)).astype(object)
    return d.set_index("flow_id")["familia"]


def emax_exact(valores, k=3):
    v = np.sort(np.asarray(valores, dtype=float))
    n = len(v)
    if n < k:
        return np.nan
    i = np.arange(1, n + 1)
    return float((v * comb(i - 1, k - 1) / comb(n, k)).sum())


def montar_tabela(runs: pd.DataFrame, fam_flow: pd.Series, fams: list, bases: list) -> pd.DataFrame:
    r = runs[[T, F, V]].assign(familia=lambda x: x[F].map(fam_flow))
    r = r[r["familia"].isin(fams)]
    tab = r.groupby([T, "familia"])[V].apply(emax_exact).unstack()
    return tab.reindex(index=bases, columns=fams)


# ---------------------------------------------------------------- avaliação
def avaliar(tab: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    Y = tab.copy()
    Y.index = Y.index.astype(str)
    det, _ = avaliar_lodo(X.loc[Y.index], Y, config=PADRAO)
    return det


def resumir(det: pd.DataFrame) -> dict:
    r = det.groupby("metodo")["regret"].mean()
    d = diferencas(det)
    media, lo, hi = ic_media(d.to_numpy())
    return {"regret_knn": r["k-NN (k=5) [Confirmatório]"], "regret_baseline": r["Baseline (ranking médio)"],
            "dif_media": media, "ic95_inf": lo, "ic95_sup": hi, "v_e_d": placar(d.to_numpy()), "d": d}


def validar_sem_limpeza(tabelas, raw_auc, flows_v3, fam_flow, fams, dados, pasta) -> None:
    """Compara 'sem limpeza' com as tabelas salvas e explica qualquer diferença.

    O notebook 01 (células 63 e 85) mapeia os runs brutos pelos flows que sobreviveram à
    limpeza (merge inner); runs de flows inteiramente removidos ficam de fora. Aqui, todos
    os runs das 22 famílias entram, como pede 'sem limpeza'.
    """
    fora = raw_auc[F].map(fam_flow).isin(fams) & ~raw_auc[F].isin(flows_v3)
    print(f"runs de AUC em flows removidos por inteiro pela v3: {int(fora.sum())} "
          f"({raw_auc.loc[fora, F].nunique()} flows)")
    for m in pasta:
        ref = pd.read_parquet(dados / pasta[m] / "tab_sub3_sem_limpeza.parquet")
        novo = tabelas[SEM_LIMPEZA, m]
        assert novo.isna().equals(ref.isna()), f"máscara de 'sem limpeza' de {m} difere"
        dif = (novo - ref).abs().to_numpy(float)
        print(f"'sem limpeza' de {m} contra a tabela salva: diferença máxima "
              f"{np.nanmax(dif):.5f}; células que diferem: {int((dif > 1e-12).sum())}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pular-validacao", action="store_true",
                    help="apenas para testes com dados sintéticos")
    args = ap.parse_args()

    dados = RAIZ / "data"
    saida = RAIZ / "results/sensibilidade_limpeza"
    saida.mkdir(parents=True, exist_ok=True)

    print("lendo runs brutos...", flush=True)
    bruto = {
        "AUC": pd.read_parquet(dados / "runs_consolidado.parquet", columns=[T, R, F, V]),
        "Acurácia": pd.read_parquet(dados / "runs_acuracia_consolidado.parquet", columns=[T, R, F, V]),
    }
    pasta = {"AUC": "tabelas", "Acurácia": "tabelas_acuracia"}
    fam_flow = familia_por_flow(pd.read_csv(dados / "flows.csv"))
    fams_tab = pd.read_csv(dados / "familias.csv", index_col=0)
    fams = sorted(fams_tab[fams_tab["final"]].index.tolist())

    ref_60 = {m: pd.read_parquet(dados / pasta[m] / "tab_sub3.parquet") for m in pasta}
    bases = list(ref_60["AUC"].index)
    mascara = ref_60["AUC"].notna()  # mesma máscara de células para todas as variantes (16.1)
    nucleo = pd.read_parquet(dados / "tabelas/nucleo_sub3_sem_fracas.parquet")
    nucleo_idx, nucleo_cols = list(nucleo.index), list(nucleo.columns)
    X, _ = _carregar_dados_reais(dados / "tabelas/tab_sub3.parquet", dados / "metacaracteristicas.csv")

    flows_v3 = None
    nomes = list(VARIANTES) + [SO_EXATO, SEM_LIMPEZA]
    tabelas, removidos, linhas, base_d = {}, {}, [], {}
    for nome in nomes:
        print(f"variante: {nome}", flush=True)
        auc_limpo = limpar(bruto["AUC"], nome)
        ids_limpos = set(auc_limpo[R])
        removidos[nome] = len(bruto["AUC"]) - len(auc_limpo)
        runs = {"AUC": auc_limpo,
                "Acurácia": bruto["Acurácia"][bruto["Acurácia"][R].isin(ids_limpos)]}
        for m in pasta:
            tab = montar_tabela(runs[m], fam_flow, fams, bases).where(mascara)
            tabelas[nome, m] = tab
            tab.to_parquet(saida / f"tab_sub3_{m}_{re.sub(r'[^a-z0-9]+', '_', nome.lower())}.parquet")

        if nome == "v3 (referência)" and not args.pular_validacao:
            esperado = pd.read_parquet(dados / "runs_limpos_v3.parquet", columns=[R, F])
            assert ids_limpos == set(esperado[R]), "a réplica da v3 não reproduz runs_limpos_v3"
            for m in pasta:
                a, b = tabelas[nome, m].to_numpy(float), ref_60[m].to_numpy(float)
                assert np.allclose(a, b, atol=1e-12, equal_nan=True), f"tab_sub3 de {m} difere"
            flows_v3 = set(esperado[F])
            print("OK: a réplica da v3 reproduz exatamente os runs e as tabelas atuais")
        if nome == SEM_LIMPEZA and not args.pular_validacao:
            validar_sem_limpeza(tabelas, bruto["AUC"], flows_v3, fam_flow, fams, dados, pasta)

        for m in pasta:
            for recorte in ("45x17", "60x22"):
                tab = (tabelas[nome, m].loc[nucleo_idx, nucleo_cols] if recorte == "45x17"
                       else tabelas[nome, m])
                res = resumir(avaliar(tab, X))
                base_d[nome, m, recorte] = res.pop("d")
                ref_v3 = tabelas.get(("v3 (referência)", m))
                mudam = np.nan
                if ref_v3 is not None:
                    ref_rec = (ref_v3.loc[nucleo_idx, nucleo_cols] if recorte == "45x17" else ref_v3)
                    mudam = int(((tab - ref_rec).abs() > LIM).sum().sum())
                linhas.append({"metrica": m, "recorte": recorte, "variante": nome,
                               "runs_removidos_auc": removidos[nome], "celulas_mudam_mais_que_LIM": mudam,
                               "nan_na_tabela": int(tab.isna().sum().sum()), **res})

    t = pd.DataFrame(linhas)
    # mudança em relação à v3: IC da média de (d_variante - d_v3), por base
    delta = []
    for _, l in t.iterrows():
        d = base_d[l["variante"], l["metrica"], l["recorte"]]
        d0 = base_d["v3 (referência)", l["metrica"], l["recorte"]]
        mm, lo, hi = ic_media((d - d0.loc[d.index]).to_numpy().round(12))
        delta.append((mm, lo, hi))
    t[["mudanca_vs_v3", "mudanca_ic_inf", "mudanca_ic_sup"]] = delta
    t.to_csv(saida / "sensibilidade_limpeza.csv", index=False)

    for (m, recorte), g in t.groupby(["metrica", "recorte"], sort=False):
        print(f"\n=== {m} | {recorte}: k-NN (k=5) menos baseline ===")
        cols = ["variante", "runs_removidos_auc", "celulas_mudam_mais_que_LIM", "regret_knn",
                "regret_baseline", "dif_media", "ic95_inf", "ic95_sup", "v_e_d",
                "mudanca_vs_v3", "mudanca_ic_inf", "mudanca_ic_sup"]
        print(g[cols].to_string(index=False, float_format="{:.5f}".format))
    print(f"\nSalvo em: {saida}")


if __name__ == "__main__":
    main()