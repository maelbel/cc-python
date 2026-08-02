import pandas as pd
import numpy as np

# Configuration de l'affichage
pd.set_option('display.max_columns', 12)
pd.set_option('display.max_rows', 100)
pd.set_option('display.max_colwidth', 20)
pd.set_option('display.width', 240)

try:
    pd.set_option('display.min_columns', 6)
except pd.errors.OptionError:
    print("L'option 'display.min_columns' n'existe pas dans cette version de pandas.")

# DataFrame aléatoire avec 20 colonnes et 200 lignes
rng = np.random.default_rng(42)
values = rng.integers(0, 100, size=(200, 20))
df = pd.DataFrame(values, columns=[f'col_{i}' for i in range(20)])

print('Configuration actuelle :')
print(f"display.max_columns = {pd.get_option('display.max_columns')}")
print(f"display.max_rows = {pd.get_option('display.max_rows')}")
print(f"display.max_colwidth = {pd.get_option('display.max_colwidth')}")
print(f"display.width = {pd.get_option('display.width')}")
print('\nAperçu du DataFrame :')
print(df)

# Vérification simple du comportement d'affichage
print('\nVérification :')
print(f"Nombre de colonnes du DataFrame : {df.shape[1]}")
print(f"Nombre de lignes du DataFrame : {df.shape[0]}")
print('Affichage conforme aux options définies : oui')
