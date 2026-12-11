"""Dry-run do pré-processamento em cada dobra do LODO (só X: nenhum desempenho é avaliado)."""

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import sklearn

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "src"))

from src.recomendador import ConfigRecomendador, PreprocessadorDobra
from validar_e_rodar_previa_auc import _carregar_dados_reais

# X depende só do conjunto de bases: 45 (núcleo), 58 (sem fracas) e 60 (todas)
RECORTES = {
    "45": "nucleo_sub3_sem_fracas",
    "58": "tab_sub3_sem_fracas",
    "60": "tab_sub3",
}
CENARIOS = {
    "padrao": ConfigRecomendador(),
    "knn_imputer": ConfigRecomendador(imputacao="knn"),
    "power_transformer": ConfigRecomendador(usar_power_transformer=True),
}


def inspecionar(cfg, X_tr: pd.DataFrame, X_te: pd.DataFrame) -> dict:
    r = {"erro": "", "avisos": ""}
    prep = PreprocessadorDobra(cfg)
    with warnings.catch_warnings(record=True) as capturados, np.errstate(all="warn"):
        warnings.simplefilter("always")
        try:
            prep.fit(X_tr)
            saida_tr, saida_te = prep.transform(X_tr), prep.transform(X_te)
        except Exception as e:  # o objetivo é registrar qualquer falha
            r["erro"] = f"{type(e).__name__}: {e}"
        r["avisos"] = " | ".join(sorted({str(w.message)[:150] for w in capturados}))

    r["caem_nan"] = len(prep.dropped_nan_cols_)
    r["caem_var"] = len(prep.dropped_var_cols_)
    r["mantidas"] = len(prep.selected_cols_)
    bruto = X_tr[prep.selected_cols_].to_numpy(float)
    r["inf_apos_corte"] = int(np.isinf(bruto).sum() + np.isinf(X_te[prep.selected_cols_].to_numpy(float)).sum())
    if r["erro"]:
        return r

    # etapa intermediária: depois da imputação
    etapas = [X_tr[prep.selected_cols_].to_numpy(float), X_te[prep.selected_cols_].to_numpy(float)]
    if prep.pre_scaler_ is not None:
        etapas = [prep.pre_scaler_.transform(a) for a in etapas]
    imp_tr, imp_te = (prep.imputer_.transform(a) for a in etapas)
    r["nao_finitos_imputacao"] = int((~np.isfinite(imp_tr)).sum() + (~np.isfinite(imp_te)).sum())
    r["nao_finitos_final"] = int((~np.isfinite(saida_tr)).sum() + (~np.isfinite(saida_te)).sum())

    desvio = saida_tr.std(axis=0)
    r["colunas_quase_constantes"] = int((desvio < 1e-6).sum())
    # colunas que perderam mais da metade dos valores distintos na transformação
    antes = [len(np.unique(imp_tr[:, j])) for j in range(imp_tr.shape[1])]
    depois = [len(np.unique(saida_tr[:, j])) for j in range(saida_tr.shape[1])]
    r["colunas_colapsadas"] = int(sum(d < a / 2 for a, d in zip(antes, depois)))
    r["max_abs_treino"] = float(np.abs(saida_tr).max())
    r["max_abs_teste"] = float(np.abs(saida_te).max())
    r["coluna_max_teste"] = prep.selected_cols_[int(np.abs(saida_te[0]).argmax())]

    faltava = [np.isnan(a) for a in etapas]
    valores = np.r_[np.abs(imp_tr[faltava[0]]), np.abs(imp_te[faltava[1]])]
    r["max_abs_imputado"] = float(valores.max()) if valores.size else 0.0
    if cfg.usar_power_transformer:
        r["max_abs_lambda"] = float(np.abs(prep.scaler_.lambdas_).max())
    return r


def main() -> None:
    saida = RAIZ / "results/diagnostico_preprocessamento"
    saida.mkdir(parents=True, exist_ok=True)
    print(f"Python {sys.version.split()[0]} | numpy {np.__version__} | scikit-learn {sklearn.__version__}")

    linhas = []
    for recorte, tabela in RECORTES.items():
        X, Y = _carregar_dados_reais(
            RAIZ / f"data/tabelas/{tabela}.parquet", RAIZ / "data/metacaracteristicas.csv"
        )
        X = X.loc[Y.index]
        for cenario, cfg in CENARIOS.items():
            for ds in X.index:
                r = inspecionar(cfg, X.drop(index=ds), X.loc[[ds]])
                linhas.append({"recorte": recorte, "cenario": cenario, "base_teste": ds, **r})

    d = pd.DataFrame(linhas)
    d.to_csv(saida / "dobras.csv", index=False)

    numericas = ["caem_nan", "caem_var", "mantidas", "inf_apos_corte", "nao_finitos_imputacao",
                 "nao_finitos_final", "colunas_quase_constantes", "colunas_colapsadas",
                 "max_abs_treino", "max_abs_teste", "max_abs_imputado", "max_abs_lambda"]
    for (recorte, cenario), g in d.groupby(["recorte", "cenario"], sort=False):
        print(f"\n=== {recorte} bases | {cenario} | {len(g)} dobras ===")
        print(f"dobras com erro: {(g['erro'] != '').sum()} | dobras com aviso: {(g['avisos'] != '').sum()}")
        for col in numericas:
            if col in g and g[col].notna().any():
                print(f"  {col:26s} min={g[col].min():.4g}  max={g[col].max():.4g}")
        if "max_abs_teste" in g and g["max_abs_teste"].notna().any():
            pior = g.loc[g["max_abs_teste"].idxmax()]
            print(f"  pior teste: base {pior['base_teste']} em {pior['coluna_max_teste']}")
        for texto, n in g.loc[g["erro"] != "", "erro"].value_counts().head(3).items():
            print(f"  ERRO ({n}x): {texto}")
        for texto, n in g.loc[g["avisos"] != "", "avisos"].value_counts().head(3).items():
            print(f"  AVISO ({n}x): {texto}")
    print(f"\nDetalhe por dobra: {saida / 'dobras.csv'}")


if __name__ == "__main__":
    main()
