"""Seleção de atributos por correlação de Spearman (decisions.md, 16.13). Exploratório, sem p-valor.

Uso: python src/rodar_selecao_atributos.py
"""

from dataclasses import replace
from pathlib import Path
import sys

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "src"))

from src.recomendador import PreprocessadorDobra, avaliar_lodo
from validar_e_rodar_previa_auc import _carregar_dados_reais
from rodar_inferencia import placar
from rodar_blocos_4_5 import METRICAS, PADRAO, diferencas, ic_media

SAIDA = RAIZ / "results/selecao_atributos"


def main() -> None:
    SAIDA.mkdir(parents=True, exist_ok=True)
    configs = {"sem_filtro": PADRAO, "com_filtro": replace(PADRAO, limiar_correlacao=0.9)}
    linhas = []
    for metrica, pasta in METRICAS.items():
        X, com = _carregar_dados_reais(RAIZ / f"data/{pasta}/nucleo_sub3_sem_fracas.parquet",
                                       RAIZ / "data/metacaracteristicas.csv")
        sem = pd.read_parquet(RAIZ / f"data/{pasta}/tab_sub3_sem_limpeza.parquet")
        sem.index = sem.index.astype(str)
        sem = sem.reindex(index=com.index, columns=com.columns)
        assert not sem.isna().any().any()
        for limpeza, Y in (("com", com), ("sem", sem)):
            regret = {}
            for nome, cfg in configs.items():
                det, _ = avaliar_lodo(X.loc[Y.index], Y, config=cfg)
                det.to_csv(SAIDA / f"detalhado_{nome}_{limpeza}_{metrica}.csv", index=False)
                d = diferencas(det)
                knn = det[det.metodo.str.contains("k=5")].set_index("dataset_id")
                base = det[det.metodo.str.startswith("Baseline")]
                media, inf, sup = ic_media(d.to_numpy())
                regret[nome] = knn.regret
                n = [len(PreprocessadorDobra(cfg).fit(X.loc[Y.index].drop(i)).selected_cols_) for i in Y.index]
                linhas.append({"metrica": metrica, "limpeza": limpeza, "cenario": nome,
                               "colunas_min": min(n), "colunas_max": max(n),
                               "regret_knn": knn.regret.mean(), "regret_baseline": base.regret.mean(),
                               "top1_tol_knn": knn.top1_tol.mean(), "dif_media": media,
                               "ic95_inf": inf, "ic95_sup": sup, "v_e_d": placar(d.to_numpy())})
            delta = ic_media((regret["com_filtro"] - regret["sem_filtro"]).to_numpy().round(12))
            linhas.append({"metrica": metrica, "limpeza": limpeza, "cenario": "mudanca_knn (com - sem filtro)",
                           "dif_media": delta[0], "ic95_inf": delta[1], "ic95_sup": delta[2]})
    t = pd.DataFrame(linhas)
    t.to_csv(SAIDA / "selecao_atributos.csv", index=False)
    print(t.to_string(index=False, float_format="{:.5f}".format))


if __name__ == "__main__":
    main()
