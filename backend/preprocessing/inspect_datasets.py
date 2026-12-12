
from pathlib import Path
import pandas as pd

# Chemin vers les fichiers Excel
RAW_DIR = Path("data/raw")

for file in RAW_DIR.iterdir():

    if file.suffix.lower() not in [".xlsx", ".xls"]:
        continue

    print("\n" + "=" * 70)
    print(f"FICHIER : {file.name}")
    print("=" * 70)

    excel = pd.ExcelFile(file)

    for sheet in excel.sheet_names:

        print(f"\n--- FEUILLE : {sheet} ---")

        df = pd.read_excel(file, sheet_name=sheet)

        if "indicateurs-sectoriels" in file.name:
            print("\nCONTENU COMPLET DU DATASET :")
            print(df.to_string(index=True, header=False))

        print("\nDimensions :", df.shape)

        print("\nColonnes :")
        print(df.columns.tolist())

        print("\nTypes de données :")
        print(df.dtypes)

        print("\nValeurs manquantes :")
        print(df.isnull().sum())

        print("\nPremières lignes :")
        print(df.head().to_string(index=False))
