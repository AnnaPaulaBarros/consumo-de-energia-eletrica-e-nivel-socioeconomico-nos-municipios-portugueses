import geopandas as gpd
gdf = gpd.read_file(r'C:/Users/annap/OneDrive/Desktop/Anna Paula Barros da Silva 129253/Continente_CAOP2025.gpkg')
print('Colunas:', gdf.columns.tolist())
print(gdf.head(3).drop(columns='geometry').to_string())
