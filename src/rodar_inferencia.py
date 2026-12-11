"""Inferência da Seção 16.6 (com os registros da 16.7) no núcleo 45 x 17, em AUC e acurácia."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "src"))

from src.recomendador import avaliar_lodo, dispersao_aleatorio, resumir_resultados
from validar_e_rodar_previa_auc import _carregar_dados_reais
from rodar_logo_auc import GRUPOS

BASELINE = "Baseline (ranking médio)"
PRINCIPAL = "k-NN (k=5) [Confirmatório]"
ALEATORIO = "Aleatório (analítico)"
B, SEED = 10_000, 42
TABELAS = {
    "auc": RAIZ / "data/tabelas/nucleo_sub3_sem_fracas.parquet",
    "acuracia": RAIZ / "data/tabelas_acuracia/nucleo_sub3_sem_fracas.parquet",
}


def placar(d: np.ndarray) -> str:
    """Vitórias/empates/derrotas do k-NN (d < 0 significa arrependimento menor)."""
    return f"{(d < 0).sum()}/{(d == 0).sum()}/{(d > 0).sum()}"


def comparar(detalhado: pd.DataFrame) -> list[dict]:
    """k-NN menos baseline, pareado por base, com IC 95% por bootstrap."""
    base = detalhado[detalhado["metodo"] == BASELINE].set_index("dataset_id")
    linhas = []
    for metodo in detalhado["metodo"].unique():
        if not metodo.startswith("k-NN"):
            continue
        knn = detalhado[detalhado["metodo"] == metodo].set_index("dataset_id").loc[base.index]
        d = (knn["regret"] - base["regret"]).to_numpy(float).round(12)
        # as mesmas reamostragens para todos os métodos e métricas
        idx = np.random.default_rng(SEED).integers(0, len(d), size=(B, len(d)))
        medidas = [("regret_media", d, np.mean), ("regret_mediana", d, np.median)]
        for col in ("regret_top3", "top1_estrito", "top1_tol", "hit3_estrito", "hit3_tol"):
            medidas.append((col, (knn[col] - base[col]).to_numpy(float), np.mean))
        for nome, dif, estat in medidas:
            lo, hi = np.percentile(estat(dif[idx], axis=1), [2.5, 97.5])
            linhas.append({"metodo": metodo, "medida": nome, "diferenca": estat(dif),
                           "ic95_inf": lo, "ic95_sup": hi, "placar_v_e_d": placar(d)})
    return linhas


def estratificar(detalhado: pd.DataFrame, Y: pd.DataFrame, binaria: pd.Series) -> pd.DataFrame:
    partes = []
    for estrato, ids in (("total", Y.index), ("binarias", Y.index[binaria]),
                         ("multiclasse", Y.index[~binaria])):
        sub = detalhado[detalhado["dataset_id"].isin(ids)]
        res = resumir_resultados(sub)
        res.loc[res["metodo"] == ALEATORIO,
                ["regret_dp", "regret_mediano", "regret_p90"]] = dispersao_aleatorio(Y.loc[ids])
        res.insert(0, "estrato", estrato)
        partes.append(res)
    return pd.concat(partes, ignore_index=True)


def main() -> None:
    saida = RAIZ / "results/inferencia_45x17"
    saida.mkdir(parents=True, exist_ok=True)

    for metrica, caminho in TABELAS.items():
        X, Y = _carregar_dados_reais(caminho, RAIZ / "data/metacaracteristicas.csv")
        assert Y.shape == (45, 17) and not Y.isna().any().any()
        binaria = X.loc[Y.index, "nr_class"] == 2

        for analise, grupos in (("lodo", None), ("logo", GRUPOS)):
            detalhado, _ = avaliar_lodo(X, Y, grupos=grupos)
            nome = f"{analise}_{metrica}"
            comp = pd.DataFrame(comparar(detalhado))
            estratos = estratificar(detalhado, Y, binaria)
            detalhado.to_csv(saida / f"detalhado_{nome}.csv", index=False)
            comp.to_csv(saida / f"comparacao_{nome}.csv", index=False)
            estratos.to_csv(saida / f"estratos_{nome}.csv", index=False)

            print(f"\n=== {metrica.upper()} | {analise.upper()} | k=5 menos baseline ===")
            print(comp[comp["metodo"] == PRINCIPAL].drop(columns="metodo")
                  .to_string(index=False, float_format="%.5f"))

            r = detalhado.pivot(index="dataset_id", columns="metodo", values="regret")
            d = (r[PRINCIPAL] - r[BASELINE]).round(12)
            for estrato, mascara in (("binarias", binaria), ("multiclasse", ~binaria)):
                s = d.loc[Y.index[mascara]].to_numpy()
                print(f"{estrato}: n={len(s)} | dif. média={s.mean():.5f} | V/E/D={placar(s)}")

            if analise == "lodo":  # único teste confirmatório (16.6)
                p = wilcoxon(d.to_numpy(), zero_method="wilcox", alternative="two-sided").pvalue
                print(f"Wilcoxon confirmatório: p = {p:.4f} | V/E/D = {placar(d.to_numpy())}")


if __name__ == "__main__":
    main()
