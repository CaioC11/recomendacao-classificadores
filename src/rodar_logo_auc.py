"""Leave-one-group-out exploratório em AUC, núcleo 45 x 17 (decisions.md, 16.7)."""

from pathlib import Path
import sys

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "src"))

from src.recomendador import avaliar_lodo, formatar_tabela_markdown
from validar_e_rodar_previa_auc import _carregar_dados_reais

NASA = [3902, 3903, 3904, 3913, 3917, 3918]
MFEAT = [12, 14, 16, 18, 22, 146824]
GRUPOS = {**{str(t): "nasa" for t in NASA}, **{str(t): "mfeat" for t in MFEAT}}


def main() -> None:
    X, Y = _carregar_dados_reais(
        RAIZ / "data/tabelas/nucleo_sub3_sem_fracas.parquet",
        RAIZ / "data/metacaracteristicas.csv",
    )
    for nome in ("nasa", "mfeat"):
        print(f"{nome}: {sum(GRUPOS.get(b) == nome for b in Y.index)} bases no núcleo")

    detalhado, resumo = avaliar_lodo(X, Y, grupos=GRUPOS)

    saida = RAIZ / "results/logo_auc_45x17"
    saida.mkdir(parents=True, exist_ok=True)
    detalhado.to_csv(saida / "logo_detalhado_45x17.csv", index=False)
    resumo.to_csv(saida / "logo_resumo_45x17.csv", index=False)
    tabela = formatar_tabela_markdown(resumo)
    (saida / "logo_resumo_45x17.md").write_text(tabela + "\n", encoding="utf-8")
    print(tabela)


if __name__ == "__main__":
    main()
