"""Limpeza no núcleo 45 x 17: com (v3) e sem limpeza, em AUC e acurácia (decisions.md, 16.9).

Exploratório e sem p-valor. Os critérios (a) e (b) da 16.8 entram só como informação.
Uso: python src/limpeza_45x17.py
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "src"))

from src.recomendador import avaliar_lodo
from validar_e_rodar_previa_auc import _carregar_dados_reais
from rodar_inferencia import placar
from rodar_blocos_4_5 import METRICAS, PADRAO, diferencas, ic_media

SAIDA = RAIZ / "results/limpeza_45x17"


def main() -> None:
    SAIDA.mkdir(parents=True, exist_ok=True)
    linhas = []
    for metrica, pasta in METRICAS.items():
        caminho_com = RAIZ / f"data/{pasta}/nucleo_sub3_sem_fracas.parquet"
        X, com = _carregar_dados_reais(caminho_com, RAIZ / "data/metacaracteristicas.csv")

        sem = pd.read_parquet(RAIZ / f"data/{pasta}/tab_sub3_sem_limpeza.parquet")
        sem.index = sem.index.astype(str)
        sem = sem.reindex(index=com.index, columns=com.columns)
        assert sem.shape == (45, 17) and not sem.isna().any().any(), "máscara do núcleo diferente"

        d = {}
        for versao, Y in (("com", com), ("sem", sem)):
            det, _ = avaliar_lodo(X.loc[Y.index], Y, config=PADRAO)
            det.to_csv(SAIDA / f"detalhado_{versao}_{metrica}.csv", index=False)
            d[versao] = diferencas(det)
        d["sem"] = d["sem"].loc[d["com"].index]

        ic = {v: ic_media(d[v].to_numpy()) for v in d}
        delta = ic_media((d["sem"] - d["com"]).to_numpy().round(12))
        zero = {v: ic[v][1] <= 0 <= ic[v][2] for v in ic}
        a = not (delta[1] <= 0 <= delta[2])
        b = zero["com"] != zero["sem"]
        for v in ("com", "sem"):
            linhas.append({"metrica": metrica, "versao": v, "dif_media": ic[v][0],
                           "ic95_inf": ic[v][1], "ic95_sup": ic[v][2],
                           "v_e_d": placar(d[v].to_numpy())})
        linhas.append({"metrica": metrica, "versao": "mudanca (sem - com)",
                       "dif_media": delta[0], "ic95_inf": delta[1], "ic95_sup": delta[2],
                       "v_e_d": f"criterio_a={a} criterio_b={b}"})

    t = pd.DataFrame(linhas)
    t.to_csv(SAIDA / "limpeza_45x17.csv", index=False)
    print("\n=== Núcleo 45 x 17: k-NN (k=5) menos baseline, arrependimento médio ===")
    print(t.to_string(index=False, float_format="{:.5f}".format))
    print(f"\nSalvo em: {SAIDA}")


if __name__ == "__main__":
    main()