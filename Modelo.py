import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ==========================================
# CARREGAR DATASET
# ==========================================
df = pd.read_csv('dataset_modelo_loglog.csv')
print(f"Dataset carregado: {df.shape[0]} municípios, {df.shape[1]} variáveis")
print(df.describe())

# ==========================================
# TRANSFORMAÇÃO LOG-LOG
# ==========================================
# Y = log(consumo_total)   — consumo de energia elétrica por consumidor
# X1 = log(ganho_medio)    — ganho médio mensal (€)
# X2 = log(ipcm)           — indicador de poder de compra concelhio
df['log_consumo'] = np.log(df['consumo_total'])
df['log_ganho']   = np.log(df['ganho_medio'])
df['log_ipcm']    = np.log(df['ipcm'])

# Remover eventuais NaN ou Inf após log
df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=['log_consumo','log_ganho','log_ipcm'])
print(f"\nObservações válidas após log: {len(df)}")

# ==========================================
# IDENTIFICAR OUTLIER: log_ganho > 7.4
# ==========================================
outlier_mask = df['log_ganho'] > 7.4
outliers = df[outlier_mask]
print("\nMunicípios com log(ganho_medio) > 7.4 (potenciais outliers):")
print(outliers[['municipio', 'ganho_medio', 'consumo_total', 'log_ganho']].to_string(index=False))

# ==========================================
# FUNÇÃO DE REGRESSÃO + DIAGNÓSTICO VIF
# ==========================================
def correr_modelo(dados, titulo):
    Y = dados['log_consumo']
    X = sm.add_constant(dados[['log_ganho', 'log_ipcm']])
    modelo = sm.OLS(Y, X).fit()

    print(f"\n{'='*60}")
    print(f"MODELO: {titulo}  (n={len(dados)})")
    print(f"{'='*60}")
    print(modelo.summary())

    vif_data = pd.DataFrame({
        'Variável': ['log_ganho', 'log_ipcm'],
        'VIF': [variance_inflation_factor(X.values, 1),
                variance_inflation_factor(X.values, 2)]
    })
    print("\nVIF:")
    print(vif_data.to_string(index=False))

    coefs = modelo.params
    print(f"\nElasticidades:")
    print(f"  log_ganho : {coefs['log_ganho']:+.4f}  → {coefs['log_ganho']:+.2f}% no consumo por 1% no ganho")
    print(f"  log_ipcm  : {coefs['log_ipcm']:+.4f}  → {coefs['log_ipcm']:+.2f}% no consumo por 1% no poder de compra")
    print(f"  R² = {modelo.rsquared:.4f}  |  R² ajustado = {modelo.rsquared_adj:.4f}")
    return modelo

# ==========================================
# MODELO COMPLETO (com outlier)
# ==========================================
modelo_completo = correr_modelo(df, "Completo (todos os municípios)")

# ==========================================
# MODELO SEM OUTLIER
# ==========================================
df_sem = df[~outlier_mask].copy()
modelo_sem = correr_modelo(df_sem, "Sem outlier (log_ganho <= 7.4)")

# ==========================================
# COMPARAÇÃO RESUMIDA
# ==========================================
print(f"\n{'='*60}")
print("COMPARAÇÃO DOS DOIS MODELOS")
print(f"{'='*60}")
print(f"{'Métrica':<25} {'Completo':>12} {'Sem outlier':>12}")
print(f"{'n municípios':<25} {len(df):>12} {len(df_sem):>12}")
print(f"{'R²':<25} {modelo_completo.rsquared:>12.4f} {modelo_sem.rsquared:>12.4f}")
print(f"{'R² ajustado':<25} {modelo_completo.rsquared_adj:>12.4f} {modelo_sem.rsquared_adj:>12.4f}")
print(f"{'coef log_ganho':<25} {modelo_completo.params['log_ganho']:>12.4f} {modelo_sem.params['log_ganho']:>12.4f}")
print(f"{'p log_ganho':<25} {modelo_completo.pvalues['log_ganho']:>12.4f} {modelo_sem.pvalues['log_ganho']:>12.4f}")
print(f"{'coef log_ipcm':<25} {modelo_completo.params['log_ipcm']:>12.4f} {modelo_sem.params['log_ipcm']:>12.4f}")
print(f"{'p log_ipcm':<25} {modelo_completo.pvalues['log_ipcm']:>12.4f} {modelo_sem.pvalues['log_ipcm']:>12.4f}")

# ==========================================
# GRÁFICOS — painel 2x3: completo (cima) vs sem outlier (baixo)
# ==========================================
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Diagnóstico do Modelo Log-Log', fontsize=14)

for row, (mod, dados, label) in enumerate([
    (modelo_completo, df,      'Completo'),
    (modelo_sem,      df_sem,  'Sem outlier'),
]):
    # --- Coluna 0: Resíduos vs Ajustados ---
    axes[row, 0].scatter(mod.fittedvalues, mod.resid, alpha=0.7, edgecolors='k', linewidths=0.4)
    axes[row, 0].axhline(0, color='red', linestyle='--')
    axes[row, 0].set_xlabel('Valores Ajustados (log)')
    axes[row, 0].set_ylabel('Resíduos')
    axes[row, 0].set_title(f'[{label}] Resíduos vs Ajustados')

    # --- Coluna 1: Q-Q plot ---
    sm.qqplot(mod.resid, line='s', ax=axes[row, 1], alpha=0.7)
    axes[row, 1].set_title(f'[{label}] Q-Q Plot dos Resíduos')

    # --- Coluna 2: log_ganho vs log_consumo com valores preditos pelo modelo completo ---
    axes[row, 2].scatter(dados['log_ganho'], dados['log_consumo'],
                         alpha=0.7, edgecolors='k', linewidths=0.4, label='Observado')
    # Valores preditos pelo modelo múltiplo (ordenados por log_ganho para visualização)
    sort_idx = dados['log_ganho'].argsort()
    axes[row, 2].plot(dados['log_ganho'].iloc[sort_idx], mod.fittedvalues.iloc[sort_idx],
                      color='red', linewidth=1.5, label='Predito (modelo múltiplo)')
    # Assinalar outlier no gráfico superior
    if row == 0 and len(outliers) > 0:
        axes[row, 2].scatter(outliers['log_ganho'], outliers['log_consumo'],
                             color='orange', s=80, zorder=5, label='Outlier')
        for _, r in outliers.iterrows():
            axes[row, 2].annotate(r['municipio'], (r['log_ganho'], r['log_consumo']),
                                  textcoords='offset points', xytext=(5, 5), fontsize=8)
    axes[row, 2].set_xlabel('log(Ganho Médio)')
    axes[row, 2].set_ylabel('log(Consumo Energia)')
    axes[row, 2].set_title(f'[{label}] Observado vs Predito')
    axes[row, 2].legend(fontsize=8)

plt.tight_layout()
plt.savefig('diagnostico_modelo.png', dpi=150, bbox_inches='tight')
print("\nGráfico guardado em 'diagnostico_modelo.png'")
plt.show()
