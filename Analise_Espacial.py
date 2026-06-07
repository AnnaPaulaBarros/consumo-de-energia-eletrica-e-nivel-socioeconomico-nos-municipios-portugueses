import matplotlib
matplotlib.use('Agg')   # DEVE ser a primeira linha antes de qualquer outro import
import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from libpysal.weights import Queen
from esda.moran import Moran, Moran_Local
import spreg
import warnings
warnings.filterwarnings('ignore')

GPKG = 'Continente_CAOP2025.gpkg'
CSV  = 'dataset_modelo_loglog.csv'

# ==========================================
# 1. CARREGAR E JUNTAR DADOS
# ==========================================
df = pd.read_csv(CSV)

# Carregar apenas a camada de municípios do GPKG
gdf_mun = gpd.read_file(GPKG, layer='cont_municipios')
print("Colunas GPKG:", gdf_mun.columns.tolist())
print("CRS:", gdf_mun.crs)

# Normalizar nomes para o join (minúsculas, sem acentos)
def normalizar(s):
    import unicodedata
    s = str(s).lower().strip()
    s = unicodedata.normalize('NFKD', s).encode('ascii', errors='ignore').decode('utf-8')
    return s

gdf_mun['mun_norm'] = gdf_mun['municipio'].apply(normalizar)
df['mun_norm']      = df['municipio'].apply(normalizar)

# Dissolver freguesias → polígonos de município
gdf_mun = gdf_mun.dissolve(by='mun_norm', as_index=False)

# Join espacial
gdf = gdf_mun.merge(df, on='mun_norm', how='inner')
print(f"\nMunicípios com dados espaciais: {len(gdf)}")

# Transformações log
gdf['log_consumo'] = np.log(gdf['consumo_total'])
gdf['log_ganho']   = np.log(gdf['ganho_medio'])
gdf['log_ipcm']    = np.log(gdf['ipcm'])

# ==========================================
# 2. MAPAS COROPLÉTICOS (3 variáveis)
# ==========================================
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Municípios Portugueses — Distribuição Espacial', fontsize=14, y=1.01)

variaveis = [
    ('consumo_total', 'Consumo de Energia Elétrica\n(kWh/consumidor, 2023)', 'YlOrRd'),
    ('ganho_medio',   'Ganho Médio Mensal\n(€, 2024)',                       'Blues'),
    ('ipcm',          'Indicador de Poder de Compra\n(Base 100 = Portugal, 2023)', 'Greens'),
]

for ax, (col, titulo, cmap) in zip(axes, variaveis):
    gdf.plot(column=col, cmap=cmap, legend=True, ax=ax,
             edgecolor='grey', linewidth=0.3,
             legend_kwds={'shrink': 0.6, 'label': col})
    # Municípios sem dados a cinzento
    gdf_mun[~gdf_mun['mun_norm'].isin(gdf['mun_norm'])].plot(
        ax=ax, color='lightgrey', edgecolor='white', linewidth=0.2)
    ax.set_title(titulo, fontsize=10)
    ax.axis('off')

plt.tight_layout()
plt.savefig('mapas_coropleticos.png', dpi=150, bbox_inches='tight')
print("Mapas guardados em 'mapas_coropleticos.png'")
# plt.show()

# ==========================================
# 3. MATRIZ DE VIZINHANÇA (Queen Contiguity)
# ==========================================
# Queen: dois municípios são vizinhos se partilham pelo menos um ponto de fronteira
W = Queen.from_dataframe(gdf, silence_warnings=True)
W.transform = 'r'   # Row-standardize: cada peso = 1/n_vizinhos
print(f"\nMatriz de vizinhança (Queen):")
print(f"  Municípios: {W.n}")
print(f"  Média de vizinhos: {W.mean_neighbors:.2f}")
print(f"  Municípios isolados (sem vizinhos): {W.islands}")

# ==========================================
# 4. ÍNDICE DE MORAN GLOBAL
# ==========================================
print("\n" + "="*55)
print("AUTOCORRELAÇÃO ESPACIAL — MORAN'S I GLOBAL")
print("="*55)

for var, label in [('log_consumo', 'log(Consumo)'),
                   ('log_ganho',   'log(Ganho Médio)'),
                   ('log_ipcm',    'log(IPCM)')]:
    mi = Moran(gdf[var].values, W, permutations=999)
    sig = '***' if mi.p_sim < 0.001 else ('**' if mi.p_sim < 0.01 else ('*' if mi.p_sim < 0.05 else ''))
    print(f"  {label:<22}  I = {mi.I:+.4f}  p = {mi.p_sim:.4f}  {sig}")

print("\n  (* p<0.05  ** p<0.01  *** p<0.001 — baseado em 999 permutações)")
print("  I > 0 → clusters espaciais (municípios semelhantes agrupam-se)")
print("  I < 0 → dispersão espacial")
print("  I ≈ 0 → aleatoriedade espacial")

# Guardar objeto Moran do consumo para o gráfico LISA
moran_consumo = Moran(gdf['log_consumo'].values, W, permutations=999)

# ==========================================
# 5. MORAN SCATTER PLOT
# ==========================================
fig, ax = plt.subplots(figsize=(6, 6))
lag = W.sparse.dot(gdf['log_consumo'].values)
z   = (gdf['log_consumo'].values - gdf['log_consumo'].mean()) / gdf['log_consumo'].std()
lag_z = (lag - lag.mean()) / lag.std()

ax.scatter(z, lag_z, alpha=0.7, edgecolors='k', linewidths=0.4, s=40)
ax.axhline(0, color='grey', linewidth=0.8, linestyle='--')
ax.axvline(0, color='grey', linewidth=0.8, linestyle='--')

# Linha de regressão (inclinação = I de Moran)
m = np.polyfit(z, lag_z, 1)
x_r = np.linspace(z.min(), z.max(), 100)
ax.plot(x_r, np.polyval(m, x_r), 'r-', linewidth=2,
        label=f"I = {moran_consumo.I:.4f}  (p = {moran_consumo.p_sim:.4f})")

ax.set_xlabel("log(Consumo) — valor estandardizado")
ax.set_ylabel("Lag Espacial — média dos vizinhos")
ax.set_title("Moran Scatter Plot\nlog(Consumo de Energia)")
ax.legend()
plt.tight_layout()
plt.savefig('moran_scatter.png', dpi=150, bbox_inches='tight')
print("\nMoran scatter guardado em 'moran_scatter.png'")
# plt.show()

# ==========================================
# 6. LISA — MORAN LOCAL (cluster map)
# ==========================================
lisa = Moran_Local(gdf['log_consumo'].values, W, permutations=999, seed=42)

# Significância a 5%
sig_mask = lisa.p_sim < 0.05

# Quadrantes LISA: 1=HH, 2=LH, 3=LL, 4=HL
quadrant_labels = {1: 'Alto-Alto (HH)', 2: 'Baixo-Alto (LH)',
                   3: 'Baixo-Baixo (LL)', 4: 'Alto-Baixo (HL)'}
cores = {1: '#d7191c', 2: '#abd9e9', 3: '#2c7bb6', 4: '#fdae61'}

gdf['lisa_q']    = lisa.q
gdf['lisa_sig']  = sig_mask.astype(int)
gdf['lisa_color'] = 'lightgrey'
for q, cor in cores.items():
    mask = (gdf['lisa_q'] == q) & (gdf['lisa_sig'] == 1)
    gdf.loc[mask, 'lisa_color'] = cor

fig, ax = plt.subplots(figsize=(8, 8))
gdf.plot(color=gdf['lisa_color'], edgecolor='grey', linewidth=0.3, ax=ax)
gdf_mun[~gdf_mun['mun_norm'].isin(gdf['mun_norm'])].plot(
    ax=ax, color='white', edgecolor='grey', linewidth=0.2)

patches = [mpatches.Patch(color=c, label=l) for q, (l, c) in
           {1: ('Alto-Alto (HH)', '#d7191c'), 2: ('Baixo-Alto (LH)', '#abd9e9'),
            3: ('Baixo-Baixo (LL)', '#2c7bb6'), 4: ('Alto-Baixo (HL)', '#fdae61'),
            0: ('Não significativo', 'lightgrey')}.items()]
ax.legend(handles=patches, loc='lower left', fontsize=9, title='Clusters LISA (p<0.05)')
ax.set_title("Moran Local (LISA) — Consumo de Energia\nClusters espaciais significativos (p < 0.05)", fontsize=12)
ax.axis('off')
plt.tight_layout()
plt.savefig('lisa_cluster_map.png', dpi=150, bbox_inches='tight')
print("Mapa LISA guardado em 'lisa_cluster_map.png'")
# plt.show()

# ==========================================
# 7. REGRESSÃO ESPACIAL
# ==========================================
print("\n" + "="*55)
print("REGRESSÃO ESPACIAL")
print("="*55)

y  = gdf['log_consumo'].values.reshape(-1, 1)
X  = gdf[['log_ganho', 'log_ipcm']].values
Xc = np.hstack([np.ones((len(y), 1)), X])  # com constante

W_orig = Queen.from_dataframe(gdf, silence_warnings=True)   # não row-standardize para spreg

# --- OLS base ---
ols = spreg.OLS(y, X, w=W_orig, name_y='log_consumo',
                name_x=['log_ganho', 'log_ipcm'],
                spat_diag=True, moran=True)
print("\n[OLS com diagnóstico espacial]")
print(f"  R²           = {ols.r2:.4f}")
print(f"  Moran's I resíduos:  I = {ols.moran_res[0]:.4f}  p = {ols.moran_res[2]:.4f}")
print(f"  LM-lag  stat = {ols.lm_lag[0]:.4f}  p = {ols.lm_lag[1]:.4f}")
print(f"  LM-erro stat = {ols.lm_error[0]:.4f}  p = {ols.lm_error[1]:.4f}")
print("  → Se LM-lag significativo  → Spatial Lag Model")
print("  → Se LM-erro significativo → Spatial Error Model")

# --- Spatial Lag Model ---
slag = spreg.ML_Lag(y, X, w=W_orig, name_y='log_consumo',
                    name_x=['log_ganho', 'log_ipcm'])
print("\n[Spatial Lag Model (ML)]")
print(f"  Log-Lik      = {slag.logll:.4f}")
print(f"  AIC          = {slag.aic:.4f}")
print(f"  rho (W·y)    = {slag.rho:.4f}  (efeito de difusão espacial)")
coef_names_slag = ['CONSTANT', 'log_ganho', 'log_ipcm']
for name, b, se, (z, p) in zip(coef_names_slag, slag.betas.flatten(), slag.std_err, slag.z_stat):
    sig = '***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else ''))
    print(f"  {name:<15}  coef={b:+.4f}  se={se:.4f}  z={z:.3f}  p={p:.4f}  {sig}")

# --- Spatial Error Model ---
serr = spreg.ML_Error(y, X, w=W_orig, name_y='log_consumo',
                      name_x=['log_ganho', 'log_ipcm'])
print("\n[Spatial Error Model (ML)]")
print(f"  Log-Lik      = {serr.logll:.4f}")
print(f"  AIC          = {serr.aic:.4f}")
print(f"  lambda (erros)= {serr.lam:.4f}  (autocorrelacao espacial nos erros)")
coef_names_serr = ['CONSTANT', 'log_ganho', 'log_ipcm']
for name, b, se, (z, p) in zip(coef_names_serr, serr.betas.flatten(), serr.std_err, serr.z_stat):
    sig = '***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else ''))
    print(f"  {name:<15}  coef={b:+.4f}  se={se:.4f}  z={z:.3f}  p={p:.4f}  {sig}")

# --- Comparação de modelos ---
print("\n" + "="*55)
print("COMPARAÇÃO DE MODELOS")
print("="*55)
print(f"{'Modelo':<25} {'Log-Lik':>10} {'AIC':>10}")
print(f"{'OLS':<25} {ols.logll:>10.4f} {ols.aic:>10.4f}")
print(f"{'Spatial Lag':<25} {slag.logll:>10.4f} {slag.aic:>10.4f}")
print(f"{'Spatial Error':<25} {serr.logll:>10.4f} {serr.aic:>10.4f}")
print("→ Menor AIC indica melhor ajuste")
