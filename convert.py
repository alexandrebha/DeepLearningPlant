import pandas as pd
import os

# 1. On essaie de lire le fichier Excel (mets ici le nom EXACT de ton fichier Excel)
# Si ton fichier s'appelle encore "Data_v2.csv" mais que c'est un excel déguisé, 
# change le nom ci-dessous pour "Data_v2.csv" mais garde la fonction read_excel !
input_file = "Data_v2.xls" 

print(f"Tentative de lecture de {input_file}...")

try:
    # On essaie de le lire comme un Excel
    df = pd.read_excel(input_file)
    print("Succès ! Fichier Excel lu.")
    
    # 2. On le sauvegarde en VRAI CSV
    output_file = "dataset.csv"
    df.to_csv(output_file, index=False)
    
    print(f"Bravo ! Le fichier '{output_file}' a été créé.")
    print("Tu peux maintenant utiliser ce fichier dans ton dataloader.")
    print("-" * 30)
    print("Aperçu des colonnes :", df.columns.tolist())

except Exception as e:
    print("Erreur :", e)
    print("Si le fichier est introuvable, vérifie bien son nom dans le dossier.")