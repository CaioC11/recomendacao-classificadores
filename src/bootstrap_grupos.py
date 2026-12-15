"""Bootstrap por grupo (NASA e mfeat) vs bootstrap pareado por base (exploratório)."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from rodar_inferencia import B, SEED
from rodar_logo_auc import GRUPOS
from rodar_blocos_4_5 import diferencas, ic_media

B45 = RAIZ / "results/blocos_4_5/detalhado"
L45 = RAIZ / "results/limpeza_45x17"
SAIDA = RAIZ / "results/blocos_4_5/tabelas/bootstrap_grupos.csv"


def ler_dif(caminho: Path) -> pd.Series:
    det = pd.read_csv(caminho, dtype={"dataset_id": str})
    d = diferencas(det)
    d.index = d.index.astype(str)
    return d


def ic_grupo(d: pd.Series) -> tuple[float, float, float, int]:
    grupos = pd.Series([GRUPOS.get(ds, f"solo_{ds}") for ds in d.index], index=d.index)
    agg = d.groupby(grupos, sort=True).agg(["sum", "count"])
    assert agg.loc["nasa", "count"] == 6, "esperava 6 bases NASA"
    assert agg.loc["mfeat", "count"] in (5, 6), "esperava 5 ou 6 bases mfeat"

    somas = agg["sum"].to_numpy(float)
    tams = agg["count"].to_numpy(float)
    g = len(agg)
    idx = np.random.default_rng(SEED).integers(0, g, size=(B, g))
    medias = somas[idx].sum(axis=1) / tams[idx].sum(axis=1)
    lo, hi = np.percentile(medias, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), g


def main() -> None:
    cenarios = [
        ("AUC", "Principal (45x17)", B45 / "principal_auc.csv"),
        ("AUC", "Sem limpeza (45x17)", L45 / "detalhado_sem_AUC.csv"),
        ("AUC", "Leave-one-group-out (45x17)", B45 / "logo_auc.csv"),
        ("AUC", "60x22 (com limpeza)", B45 / "60x22_auc.csv"),
        ("AUC", "Sem limpeza (60x22)", B45 / "sem_limpeza_auc.csv"),
        ("Acurácia", "Principal (45x17)", B45 / "principal_acuracia.csv"),
        ("Acurácia", "Sem limpeza (45x17)", L45 / "detalhado_sem_Acurácia.csv"),
        ("Acurácia", "Leave-one-group-out (45x17)", B45 / "logo_acuracia.csv"),
        ("Acurácia", "60x22 (com limpeza)", B45 / "60x22_acuracia.csv"),
        ("Acurácia", "Sem limpeza (60x22)", B45 / "sem_limpeza_acuracia.csv"),
    ]

    linhas = []
    d_45 = {}
    for metrica, nome, arq in cenarios:
        d = ler_dif(arq)
        d_45[(metrica, nome)] = d
        m, lo_p, hi_p = ic_media(d.to_numpy())
        _, lo_g, hi_g, n_g = ic_grupo(d)
        linhas.append({
            "metrica": metrica,
            "cenario": nome,
            "n_bases": len(d),
            "n_grupos": n_g,
            "dif_media": m,
            "ic_pareado_inf": lo_p,
            "ic_pareado_sup": hi_p,
            "ic_grupo_inf": lo_g,
            "ic_grupo_sup": hi_g,
            "cruza_zero_grupo": lo_g <= 0 <= hi_g,
        })

    for metrica in ("AUC", "Acurácia"):
        d_com = d_45[(metrica, "Principal (45x17)")]
        d_sem = d_45[(metrica, "Sem limpeza (45x17)")].loc[d_com.index]
        delta = (d_sem - d_com).round(12)
        m, lo_p, hi_p = ic_media(delta.to_numpy())
        _, lo_g, hi_g, n_g = ic_grupo(delta)
        linhas.append({
            "metrica": metrica,
            "cenario": "Mudança sem - com (45x17)",
            "n_bases": len(delta),
            "n_grupos": n_g,
            "dif_media": m,
            "ic_pareado_inf": lo_p,
            "ic_pareado_sup": hi_p,
            "ic_grupo_inf": lo_g,
            "ic_grupo_sup": hi_g,
            "cruza_zero_grupo": lo_g <= 0 <= hi_g,
        })

    res = pd.DataFrame(linhas)
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(SAIDA, index=False)

    print("=== Bootstrap pareado vs Bootstrap por grupo (IC 95%) ===")
    print(res.to_string(index=False, float_format="{:.5f}".format))

    print("\n=== Decomposição média por grupo no 45x17 (k-NN menos baseline) ===")
    decomp = []
    for metrica in ("AUC", "Acurácia"):
        for nome in ("Principal (45x17)", "Sem limpeza (45x17)"):
            d = d_45[(metrica, nome)]
            g = pd.Series([GRUPOS.get(ds, "outras") for ds in d.index], index=d.index)
            for grp in ("nasa", "mfeat", "outras"):
                sub = d[g == grp]
                decomp.append({
                    "metrica": metrica,
                    "cenario": nome,
                    "grupo": grp,
                    "n": len(sub),
                    "dif_media": sub.mean(),
                })
    print(pd.DataFrame(decomp).to_string(index=False, float_format="{:.5f}".format))


if __name__ == "__main__":
    main()
