# Recomendação de Classificadores via Meta-Aprendizado (OpenML-CC18)

Experimento de meta-aprendizado para recomendação de famílias de algoritmos de classificação sobre a suíte **OpenML-CC18**, utilizando histórico público de execuções (*runs*) avaliadas por duas métricas — área sob a curva ROC (`area_under_roc_curve`) e acurácia (`predictive_accuracy`) — e 72 metacaracterísticas extraídas com `pymfe`. Os resultados do recomendador $k$-NN são avaliados sob protocolo congelado (`decisions.md`, Seção 16) e reportados nas duas métricas, incluindo estratificações entre bases binárias (31) e multiclasse (29) e análise por grupos de bases correlatas (`nasa` e `mfeat`).

## Estrutura do Repositório

```text
recomendacao-classificadores/
├── README.md
├── decisions.md                                # Registro completo das decisões metodológicas e adendos
├── requirements.txt                            # Dependências Python
├── .gitignore
├── src/
│   ├── extracao_runs.py                        # Coleta paginada de runs do OpenML (AUC e Acurácia)
│   ├── extracao_metacaracteristicas.py         # Extração determinística de 72 metacaracterísticas (pymfe)
│   ├── recomendador.py                         # Motor único do recomendador k-NN e pré-processamento sem vazamento
│   ├── validar_e_rodar_previa_auc.py           # Testes de sanidade/Zero-Leakage e prévia LODO em AUC (45 × 17)
│   ├── diagnostico_preprocessamento.py         # Dry-run de imputação e transformações nas dobras do LODO
│   ├── rodar_logo_auc.py                       # Avaliação Leave-One-Group-Out (NASA e mfeat) em AUC (45 × 17)
│   ├── rodar_inferencia.py                     # Inferência confirmatória (45 × 17, k=5) e estratificações
│   ├── rodar_blocos_4_5.py                     # Sensibilidades (60×22, 58×22, distância, ponderação) e figuras
│   ├── limpeza_45x17.py                        # Sensibilidade à limpeza v3 no núcleo 45 × 17 (AUC e Acurácia)
│   ├── sensibilidade_limpeza.py                # Análise de limiares da regra de limpeza (Seção 16.10)
│   ├── bootstrap_grupos.py                     # Bootstrap por grupo (36 e 50 unidades) vs. pareado por base
│   └── rodar_selecao_atributos.py              # Seleção de atributos / metacaracterísticas
├── notebooks/
│   ├── 01_preparacao_dados.ipynb               # Seleção, limpeza v3, famílias, agregação max_sub3 (AUC) e diagnósticos
│   ├── 02_pymfe_testes.ipynb                   # Testes de invariância categórica, determinismo e faltantes no pymfe
│   └── 03_preparacao_acuracia.ipynb            # Limpeza sincronizada por run_id e tabelas base × família (Acurácia)
├── data/
│   ├── cobertura_tasks.csv                     # Cobertura inicial de runs e flows nas 60 tasks selecionadas
│   ├── contagem_runs.csv                       # Estimativa de volume de runs por task usada na extração
│   ├── flows.csv                               # Catálogo dos 2.796 flows extraídos (flow_id e flow_name)
│   ├── familias.csv                            # Mapeamento das 657 famílias, cobertura e flag das 22 finais
│   ├── metacaracteristicas.csv                 # 72 descritores por base (71 pymfe + frac_missing)
│   ├── tabelas/                                # Matrizes base × família em AUC-ROC (.csv e .parquet)
│   └── tabelas_acuracia/                       # Matrizes base × família em Acurácia (.csv e .parquet)
└── results/
    ├── previa_auc_45x17/                       # Prévia LODO em AUC (45 × 17)
    ├── diagnostico_preprocessamento/           # Diagnóstico de pré-processamento por dobra (45, 58 e 60 bases)
    ├── logo_auc_45x17/                         # Resultados Leave-One-Group-Out em AUC (45 × 17)
    ├── inferencia_45x17/                       # Resultados confirmatórios, comparações pareadas e estratos
    ├── limpeza_45x17/                          # Impacto da limpeza v3 no núcleo 45 × 17 (AUC e Acurácia)
    ├── sensibilidade_limpeza/                  # Variação de limiares de limpeza e matrizes auxiliares
    ├── blocos_4_5/                             # Tabelas consolidadas, detalhados por cenário e figuras (.pdf/.png)
    └── selecao_atributos/                      # Filtro de correlação de Spearman no núcleo 45 × 17
```

> **Arquivos locais ignorados no Git (`.gitignore`):** os arquivos brutos compactados por página (`data/runs/` e `data/runs_acuracia/`), os consolidados intermediários em `.parquet` (`data/runs_consolidado.parquet`, `data/runs_limpos_v3.parquet`, `data/runs_acuracia_consolidado.parquet`), backups locais em `data/_arquivo_intermediarios/` e os logs de extração (`data/extracao*.log`) não são versionados devido ao tamanho.

## Tabelas Base × Família (`data/tabelas/` e `data/tabelas_acuracia/`)

Ambas as pastas contêm os mesmos 8 recortes alinhados por `task_id` e família (disponíveis em `.parquet` e `.csv`), além de `celulas_longa.parquet`:

| Arquivo | Dimensão | Descrição | Uso no experimento |
| :--- | :---: | :--- | :--- |
| `nucleo_sub3_sem_fracas` | 45 × 17 | `max_sub3` (runs limpos), sem células faltantes e sem bases fracas (`AUC_max < 0,70`) | **Tabela principal** de avaliação confirmatória |
| `tab_sub3_sem_fracas` | 58 × 22 | `max_sub3` (runs limpos) para todas as 22 famílias, excluindo as bases `3560` e `125920` | Sensibilidade de cobertura sem imputação |
| `tab_sub3` | 60 × 22 | `max_sub3` (runs limpos) nas 60 bases e 22 famílias (1.114 células observadas; 206 `NaN`) | Sensibilidade incluindo bases fracas |
| `nucleo_sub3` | 46 × 17 | Submatriz sem `NaN` antes da remoção da base fraca `3560` | Referência intermediária do núcleo |
| `tab_sub3_sem_limpeza` | 60 × 22 | `max_sub3` exato calculado sobre os *runs* brutos (sem a limpeza `v3`) | Sensibilidade ao efeito da limpeza |
| `tab_max` | 60 × 22 | Máximo observado por célula (runs limpos) | Sensibilidade de agregação (viés de volume/tuning) |
| `tab_med` | 60 × 22 | Mediana observada por célula (runs limpos) | Sensibilidade de agregação (desempenho típico) |
| `tab_n` | 60 × 22 | Número de *runs* válidos em cada célula (`n >= 3`) | Diagnóstico de volume amostral |

## Como Reproduzir

### 1. Ambiente

Crie e ative um ambiente virtual Python (testado em Python 3.14) e instale as dependências:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Reprodução da Modelagem e das Análises (direto dos dados versionados)

Como `data/tabelas/`, `data/tabelas_acuracia/` e `data/metacaracteristicas.csv` já estão versionados no repositório, toda a suíte de validação, inferência, sensibilidades e figuras pode ser executada diretamente:

```bash
python src/validar_e_rodar_previa_auc.py
python src/diagnostico_preprocessamento.py
python src/rodar_logo_auc.py
python src/rodar_inferencia.py
python src/limpeza_45x17.py
python src/rodar_blocos_4_5.py
python src/bootstrap_grupos.py
python src/rodar_selecao_atributos.py
```

*(Nota: `python src/sensibilidade_limpeza.py` reaplica a regra `v3` desde os runs brutos e requer `data/runs_consolidado.parquet` e `data/runs_acuracia_consolidado.parquet` presentes localmente; sem `--pular-validacao`, também exige `data/runs_limpos_v3.parquet`, usado para validar a réplica da `v3`.)*

### 3. Extração Bruta e Preparação das Tabelas (opcional)

- **Extração dos runs (`src/extracao_runs.py`):**
  ```bash
  python src/extracao_runs.py --funcao area_under_roc_curve --fase todas --dados data
  python src/extracao_runs.py --funcao predictive_accuracy --fase todas --dados data
  ```
- **Extração das metacaracterísticas (`src/extracao_metacaracteristicas.py`):**
  ```bash
  python src/extracao_metacaracteristicas.py
  ```
- **Notebooks de preparação (`notebooks/`):**
  - `01_preparacao_dados.ipynb`: consolidação, limpeza `v3`, mapeamento de famílias e geração de `data/tabelas/` (a partir da Seção 2, sem refazer chamadas à API da Seção 1).
  - `02_pymfe_testes.ipynb`: validação de invariância categórica (`one-hot-full`), determinismo (`attr_conc`) e tratamento de faltantes.
  - `03_preparacao_acuracia.ipynb`: limpeza sincronizada por `run_id` e geração de `data/tabelas_acuracia/`.

## Documentação Metodológica

Todas as justificativas quantitativas, verificações de integridade, protocolos pré-registrados, análises de sensibilidade e limitações estão registradas em [`decisions.md`](decisions.md).