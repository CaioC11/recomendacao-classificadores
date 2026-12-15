import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sensibilidade_limpeza as s

dados = s.RAIZ / "data"
bruto = pd.read_parquet(dados / "runs_consolidado.parquet", columns=[s.T, s.R, s.F, s.V])
fam_flow = s.familia_por_flow(pd.read_csv(dados / "flows.csv"))
fams_tab = pd.read_csv(dados / "familias.csv", index_col=0)
fams = sorted(fams_tab[fams_tab["final"]].index.tolist())

ref60 = pd.read_parquet(dados / "tabelas" / "tab_sub3.parquet")
bases = list(ref60.index)
mascara = ref60.notna()
ref = pd.read_parquet(dados / "tabelas" / "tab_sub3_sem_limpeza.parquet")
flows_v3 = set(pd.read_parquet(dados / "runs_limpos_v3.parquet", columns=[s.F])[s.F])

def montar(runs):
    return s.montar_tabela(runs, fam_flow, fams, bases).where(mascara)

todos = montar(bruto)                                  #Script novo faz
inner = montar(bruto[bruto[s.F].isin(flows_v3)])       #Merge inner faria

def comp(a, b):
    d = (a - b).abs().to_numpy(float)
    return np.nanmax(d), int((d > 1e-12).sum()), d

mx_t, n_t, d_t = comp(todos, ref)
mx_i, n_i, d_i = comp(inner, ref)
print(f"todos os runs vs salva : max {mx_t:.5f} | celulas que diferem {n_t}")
print(f"merge inner  vs salva : max {mx_i:.5f} | celulas que diferem {n_i}")

fora = bruto[s.F].map(fam_flow).isin(fams) & ~bruto[s.F].isin(flows_v3)
cel_fora = set(zip(bruto.loc[fora, s.T], bruto.loc[fora, s.F].map(fam_flow)))
print(f"runs fora: {int(fora.sum())} | celulas (base, familia) tocadas por eles: {len(cel_fora)}")

linhas = []
for i, j in np.argwhere(np.nan_to_num(d_t) > 1e-12):
    b, f = todos.index[i], todos.columns[j]
    linhas.append((b, f, ref.iloc[i, j], todos.iloc[i, j], inner.iloc[i, j], (b, f) in cel_fora))
df = pd.DataFrame(linhas, columns=["base", "familia", "salva", "todos", "inner", "tem_run_fora"])
print(f"das {len(df)} celulas que diferem, {int(df['tem_run_fora'].sum())} contem algum run de flow removido")
print(df.to_string(index=False))