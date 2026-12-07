import hashlib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from .config import FEATURES, TARGET, RAW_PATH


def make_raw_dataset(path=RAW_PATH):
    bunch = load_breast_cancer(as_frame=True)
    df = bunch.frame[FEATURES].copy()
    df[TARGET] = (1 - bunch.target).astype(int)      # sklearn : 0 = malin ; on inverse
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def load_data(path=RAW_PATH):
    return pd.read_csv(path)


def validate_data(df):
    # Retourne la liste des erreurs détectées ([] si les données sont valides).
    errors = []
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        return [f"colonnes manquantes : {missing}"]
    if df[FEATURES + [TARGET]].isna().any().any():
        errors.append("valeurs manquantes détectées")
    # TODO (Exercice 2) : ajouter les trois règles manquantes
        # a) Aucune valeur négative dans les caractéristiques
    if (df[FEATURES] < 0).any().any():
        errors.append("valeurs négatives dans les caractéristiques")

    # b) La cible doit être binaire : 0 ou 1
    if not set(df[TARGET].unique()).issubset({0, 1}):
        errors.append("la cible doit contenir uniquement 0 et 1")

    # c) La proportion de tumeurs malignes doit être entre 20 % et 80 %
    proportion = df[TARGET].mean()
    if not 0.20 <= proportion <= 0.80:
        errors.append("proportion de tumeurs malignes hors intervalle [20 %, 80 %]")
    return errors


def fingerprint(path=RAW_PATH):
    # TODO (Exercice 1) : retourner l'empreinte SHA-256 (hexadécimal) du fichier,
    # lue par blocs de 8192 octets (module hashlib).
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for bloc in iter(lambda: f.read(8192), b""):
            sha256.update(bloc)

    return sha256.hexdigest()
