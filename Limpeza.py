import pandas as pd

# Padrão de código de município INE: exactamente 7 dígitos seguidos de ':'
# Ex: "1111601: Arcos de Valdevez" — NUTS II/III têm menos dígitos e são excluídas
MUNICIPIO_RE = r'^\d{7}:'

# 1. Carregar os dados de Consumo de Energia Elétrica
# O ficheiro contém vários anos (2015-2023) e metadados no fundo.
# Estratégia: ler tudo, propagar o ano com ffill, filtrar 2023 e só municípios.
df_energia_raw = pd.read_csv('energia_2023.csv', sep=';', skiprows=[0, 1, 2, 3, 5],
                              encoding='latin-1', dtype=str)
df_energia_raw.columns = ['periodo', 'municipio', 'consumo_total', 'consumo_dom', 'extra']
# Propagar o ano (só preenchido na 1ª linha de cada bloco anual)
df_energia_raw['periodo'] = df_energia_raw['periodo'].str.strip().replace('', pd.NA).ffill()
# Filtrar apenas linhas do ano 2023 com código de município (7 dígitos)
df_energia = df_energia_raw[
    (df_energia_raw['periodo'] == '2023') &
    (df_energia_raw['municipio'].str.match(MUNICIPIO_RE, na=False))
][['municipio', 'consumo_total']].copy()
# Limpar valores: remover o sufixo ' &' do INE e converter vírgula decimal
df_energia['consumo_total'] = (df_energia['consumo_total']
                                .astype(str)
                                .str.replace(' &', '', regex=False)
                                .str.strip()
                                .str.replace(',', '.', regex=False))
df_energia['consumo_total'] = pd.to_numeric(df_energia['consumo_total'], errors='coerce')

# 2. Carregar os dados de Ganho Médio Mensal (INE)
# CSV com todas as unidades geográficas; filtrar apenas municípios (código 7 dígitos).
df_ganho_raw = pd.read_csv(
    'Ganho médio mensal (€) por Localização geográfica.csv.csv',
    sep=';', skiprows=[0, 1, 2, 3, 5, 6, 7], encoding='latin-1', dtype=str
)
df_ganho_raw.columns = ['municipio', 'ganho_medio'] + [f'extra_{i}' for i in range(len(df_ganho_raw.columns)-2)]
df_rendimento = df_ganho_raw[
    df_ganho_raw['municipio'].str.match(MUNICIPIO_RE, na=False)
][['municipio', 'ganho_medio']].copy()
df_rendimento['ganho_medio'] = pd.to_numeric(
    df_rendimento['ganho_medio'].astype(str).str.replace(',', '.', regex=False), errors='coerce'
)

# 3. Carregar os dados de Poder de Compra Concelhio (INE)
# Ficheiro Excel (sem ponto na extensão). Folha: 'Dados'. 5 linhas antes do cabeçalho real.
# skiprows=5 salta as linhas 0-4; a linha 5 torna-se o cabeçalho
df_poder_compra = pd.read_excel('poder_compra_2023xlsx', sheet_name='Dados', skiprows=5)
# Col 0 = nome do município (sem cabeçalho), col 1 = Indicador per Capita (IPC)
df_poder_compra = df_poder_compra.iloc[:, [0, 1]].copy()
df_poder_compra.columns = ['municipio', 'ipcm']

# ==========================================
# FUNÇÃO DE LIMPEZA DE TEXTO (Data Wrangling)
# ==========================================
def limpar_nomes(df, coluna):
    # Converte para minúsculas, remove espaços extra e garante tipo string
    df[coluna] = df[coluna].astype(str).str.lower().str.strip()
    # Remove o prefixo de código INE do tipo "1111601: " presente nos CSVs de energia e ganho
    df[coluna] = df[coluna].str.replace(r'^\d+:\s*', '', regex=True)
    # Remove acentos e caracteres especiais para evitar falhas no merge
    df[coluna] = df[coluna].str.normalize('NFKD').str.encode('ascii', errors='ignore').str.decode('utf-8')
    # Remove prefixos comuns do INE como "municipio de ..." se existirem
    df[coluna] = df[coluna].str.replace('municipio de ', '', regex=False)
    return df

# Aplicar a limpeza aos três DataFrames
df_energia = limpar_nomes(df_energia, 'municipio')
df_rendimento = limpar_nomes(df_rendimento, 'municipio')
df_poder_compra = limpar_nomes(df_poder_compra, 'municipio')

# ==========================================
# FUSÃO DOS DATASETS (Merge/Join)
# ==========================================
# Fazemos um Inner Join para garantir que apenas ficam os municípios presentes em todas as fontes
df_final = pd.merge(df_energia, df_rendimento, on='municipio', how='inner')
df_final = pd.merge(df_final, df_poder_compra, on='municipio', how='inner')

# Remover eventuais linhas agregadas que o INE coloca (como "portugal" ou "continente")
regioes_para_remover = ['portugal', 'continente', 'norte', 'centro', 'aml', 'algarve', 'alentejo']
df_final = df_final[~df_final['municipio'].isin(regioes_para_remover)]

# Guardar o dataset final limpo
df_final.to_csv('dataset_modelo_loglog.csv', index=False)
print(f"Fusão concluída com sucesso! O dataset final tem {df_final.shape[0]} municípios.")