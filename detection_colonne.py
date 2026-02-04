import pandas as pd

# On essaie de lire le fichier
try:
    df = pd.read_csv("dataset.csv")
    print("--- LISTE DES COLONNES DÉTECTÉES ---")
    print(df.columns.tolist())
    
    print("\n--- APERÇU DES 2 PREMIÈRES LIGNES ---")
    print(df.head(2))
except Exception as e:
    print(e)