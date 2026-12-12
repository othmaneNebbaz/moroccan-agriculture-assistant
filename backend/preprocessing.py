from pathlib import Path
import pandas as pd

# Dossier contenant les fichiers Excel bruts (relatif à la racine du projet)
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"


def format_number(value: float) -> str:
    """Formate un nombre sans zéros inutiles tout en préservant sa valeur."""
    if pd.isna(value):
        return ""
    if float(value).is_integer():
        return str(int(value))
    return f"{float(value):.4f}".rstrip("0").rstrip(".")


def load_livestock_documents(raw_dir: Path = RAW_DIR) -> list[dict]:
    """Lit le fichier cheptel (2010-2021) et génère des documents textuels."""
    file_path = raw_dir / "20230714-cheptel-2010-2021.xls"
    df = pd.read_excel(file_path, sheet_name="Feuil3")
    df.columns = df.columns.str.strip()

    documents = []
    for idx, row in df.iterrows():
        if pd.isna(row["Valeur"]):
            continue

        year = str(row["Occurrence"]).strip()
        filiere = str(row["Filière"]).strip()
        produit = str(row["Produit"]).strip()
        indicateur = str(row["Indicateur"]).strip()
        valeur = format_number(row["Valeur"])

        filiere_lisible = filiere.replace("_", " ")
        produit_lisible = produit.replace("_", " ")

        text = (
            f"En {year}, l'effectif de {produit_lisible} ({filiere_lisible}) "
            f"au Maroc était de {valeur} milliers de têtes "
            f"(indicateur : {indicateur}, source : cheptel)."
        )

        documents.append(
            {
                "id": f"cheptel_{idx}",
                "text": text,
                "metadata": {
                    "source": "cheptel",
                    "year": year,
                    "filiere": filiere,
                    "product": produit,
                    "indicator": indicateur,
                    "unit": "milliers de têtes",
                    "period_type": "annuel",
                },
            }
        )

    return documents


def load_crop_documents(raw_dir: Path = RAW_DIR) -> list[dict]:
    """Lit le fichier production végétale (2010-2022) et génère des documents textuels."""
    file_path = raw_dir / "20230714-production-vegetale-2010-2022(1).xlsx"
    df = pd.read_excel(file_path, sheet_name="Feuil1")

    # Supprime les espaces autour des noms de colonnes (ex: ' Valeur' -> 'Valeur')
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=["Valeur"])

    # Regroupe les lignes par saison, filière, produit et indicateur
    grouped = (
        df.groupby(["Occurrence", "Filière", "Produit", "Indicateur"], as_index=False)
        .agg(Valeur=("Valeur", "sum"), nb_entrees=("Valeur", "count"))
    )

    documents = []
    for idx, row in grouped.iterrows():
        season = str(row["Occurrence"]).strip()
        filiere = str(row["Filière"]).strip()
        produit = str(row["Produit"]).strip()
        indicateur = str(row["Indicateur"]).strip()
        valeur = format_number(row["Valeur"])
        produit_lisible = produit.replace("_", " ")

        if "Production" in indicateur:
            unit = "tonnes"
            action = "la production"
        elif "Superficie" in indicateur:
            unit = "hectares"
            action = "la superficie cultivée"
        else:
            unit = indicateur
            action = indicateur

        text = (
            f"Pendant la saison agricole {season}, {action} de {produit_lisible} "
            f"(filière {filiere}) au Maroc était de {valeur} {unit} "
            f"(indicateur : {indicateur}, source : production_vegetale)."
        )

        documents.append(
            {
                "id": f"prod_veg_{idx}",
                "text": text,
                "metadata": {
                    "source": "production_vegetale",
                    "year": season,
                    "filiere": filiere,
                    "product": produit,
                    "indicator": indicateur,
                    "unit": unit,
                    "period_type": "saison_agricole",
                },
            }
        )

    return documents


def load_sectoral_documents(raw_dir: Path = RAW_DIR) -> list[dict]:
    """Lit le fichier des indicateurs sectoriels (structure hiérarchique à 2 blocs)."""
    file_path = raw_dir / "indicateurs-sectoriels-agriculture-peche.xlsx"
    df = pd.read_excel(file_path, sheet_name="Agriculture & pêche", header=None)

    # Périodes du bloc 1 (lignes 0 à 60) et du bloc 2 (à partir de la ligne 63)
    periods_block_1 = ["2010-15", "2015/16", "2016/17", "2017/18", "2018/19", "2019/20"]
    periods_block_2 = ["2010-15", "2016", "2017", "2018", "2019", "2020"]

    current_periods = periods_block_1
    current_section = "Agriculture"
    current_indicator = ""
    current_sub_indicator = ""

    # Lignes à ignorer (titres généraux, en-têtes de colonnes, notes de source)
    skip_prefixes = (
        "Indicateurs sectoriels",
        "1 - Agriculture et pêche",
        "Source :",
        "- Ministère",
        "- Haut commissariat",
    )

    documents = []
    doc_counter = 0

    for row_idx in range(len(df)):
        label_raw = df.iloc[row_idx, 0]
        values = df.iloc[row_idx, 2:8].tolist()

        if pd.isna(label_raw):
            continue

        label = " ".join(str(label_raw).split())

        if label.startswith("Indicateurs sectoriels (Suite 1)"):
            current_periods = periods_block_2
            current_indicator = ""
            current_sub_indicator = ""
            continue

        if label.startswith(skip_prefixes):
            continue

        # Changement de grande section
        if label in ("Agriculture", "Elevage", "Pêche maritime"):
            current_section = label
            current_indicator = ""
            current_sub_indicator = ""
            continue

        # Ligne sans valeurs numériques : c'est un titre d'indicateur ou de sous-section
        has_values = any(not pd.isna(v) for v in values)
        if not has_values:
            if label == "dont (En %) :":
                current_sub_indicator = "Part en % de la production maraîchère"
            elif label in (
                "Etat de la flotte de la pêche nationale",
                "Production halieutique nationale",
            ):
                current_indicator = label
                current_sub_indicator = ""
            else:
                current_indicator = label
                current_sub_indicator = ""
            continue

        # Ligne avec valeurs numériques : on détermine l'indicateur et le produit
        if label.startswith("Moyenne des précipitations"):
            indicator_name = label
            item_name = "Précipitations nationales"
        elif label.startswith("Effectif du cheptel"):
            current_indicator = label
            indicator_name = label
            item_name = "Total cheptel"
        elif label.startswith("Poids de la viande"):
            current_indicator = label
            indicator_name = label
            item_name = "Total abattages contrôlés"
        elif label.startswith("Production des cultures maraîchères"):
            current_indicator = label
            indicator_name = label
            item_name = "Cultures maraîchères (total)"
        elif label.startswith(("Nombre de bateaux", "Tonnage (mille tonnes")):
            current_sub_indicator = label
            indicator_name = f"Flotte de pêche nationale - {label}"
            item_name = label
        elif label.startswith("dont Pêche côtière"):
            indicator_name = f"{current_sub_indicator} - {label}"
            item_name = "Pêche côtière"
        elif label.startswith(("Quantité", "Part de la pêche", "Valeur", "Prix moyen")):
            current_sub_indicator = label
            indicator_name = f"Production halieutique nationale - {label}"
            item_name = label
        elif current_sub_indicator:
            indicator_name = f"{current_sub_indicator}"
            item_name = label
        else:
            indicator_name = current_indicator if current_indicator else label
            item_name = label

        # Création d'un document par période ayant une valeur non nulle
        for col_idx, val in enumerate(values):
            if pd.isna(val):
                continue

            period = current_periods[col_idx]
            val_str = format_number(val)

            if period == "2010-15":
                period_type = "moyenne_pluriannuelle"
                period_phrase = "En moyenne sur la période 2010-2015"
            elif "/" in period:
                period_type = "saison_agricole"
                period_phrase = f"Pendant la saison agricole {period}"
            else:
                period_type = "annuel"
                period_phrase = f"En {period}"

            text = (
                f"{period_phrase}, dans le secteur {current_section}, "
                f"l'indicateur « {indicator_name} » pour {item_name} au Maroc "
                f"était de {val_str} (source : indicateurs_sectoriels)."
            )

            documents.append(
                {
                    "id": f"sectoral_{doc_counter}",
                    "text": text,
                    "metadata": {
                        "source": "indicateurs_sectoriels",
                        "year": period,
                        "section": current_section,
                        "product": item_name,
                        "indicator": indicator_name,
                        "period_type": period_type,
                    },
                }
            )
            doc_counter += 1

    return documents


def load_all_documents(raw_dir: Path = RAW_DIR) -> list[dict]:
    """Charge et combine les documents des trois datasets agricoles."""
    livestock_docs = load_livestock_documents(raw_dir)
    crop_docs = load_crop_documents(raw_dir)
    sectoral_docs = load_sectoral_documents(raw_dir)
    return livestock_docs + crop_docs + sectoral_docs


if __name__ == "__main__":
    livestock = load_livestock_documents()
    crops = load_crop_documents()
    sectoral = load_sectoral_documents()
    all_docs = livestock + crops + sectoral

    print(f"Documents cheptel              : {len(livestock)}")
    print(f"Documents production végétale  : {len(crops)}")
    print(f"Documents indicateurs sectoriels : {len(sectoral)}")
    print(f"Total documents générés        : {len(all_docs)}")

    print("\n--- Exemples (Cheptel) ---")
    for doc in livestock[:2]:
        print(" ", doc["text"])

    print("\n--- Exemples (Production végétale) ---")
    for doc in crops[:2]:
        print(" ", doc["text"])

    print("\n--- Exemples (Indicateurs sectoriels) ---")
    for doc in sectoral[:4]:
        print(" ", doc["text"])
    for doc in sectoral[-3:]:
        print(" ", doc["text"])
