import json
from datetime import datetime, timezone

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import Field, create_model

from src.config import FEATURES, MODEL_PATH, META_PATH, PRED_LOG

app = FastAPI(title="API de tri — Breast Cancer (TP MLOps)", version="1.0.0")

# Schéma d'entrée généré à partir de la configuration (noms sans espaces, valeurs >= 0)
Patient = create_model(
    "Patient",
    **{f.replace(" ", "_"): (float, Field(..., ge=0, description=f)) for f in FEATURES},
)

_state = {"model": None, "meta": {}, "n": 0, "n_malignant": 0}


def get_model():
    if _state["model"] is None:
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=503, detail="Modèle indisponible")
        _state["model"] = joblib.load(MODEL_PATH)
        if META_PATH.exists():
            _state["meta"] = json.loads(META_PATH.read_text())
    return _state["model"]


@app.get("/health")
def health():
    get_model()
    return {"status": "ok", "model_version": _state["meta"].get("registry_version")}


@app.post("/predict")
def predict(patient: Patient):
    model = get_model()
    # TODO (Exercice 9) :
    #   1. construire un DataFrame d'UNE ligne avec les colonnes FEATURES (dans cet ordre) à partir de `patient`
    data = {
        f: getattr(patient, f.replace(" ", "_"))
        for f in FEATURES
    }
    df = pd.DataFrame([data], columns=FEATURES)
    #      (attention : le champ Pydantic « mean_radius » correspond à la colonne « mean radius »)
    #   2. calculer la classe prédite (int) et la probabilité de la classe maligne (float)
    prediction = int(model.predict(df)[0])
    proba_malignant = float(model.predict_proba(df)[0][1])
    #   3. mettre à jour les compteurs _state["n"] et _state["n_malignant"]
    _state["n"] += 1
    _state["n_malignant"] += prediction
    #   4. ajouter une ligne JSON au fichier PRED_LOG : horodatage, les 10 caractéristiques, prediction, proba_malignant
    PRED_LOG.parent.mkdir(parents=True, exist_ok=True)

    log = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **data,
        "prediction": prediction,
        "proba_malignant": proba_malignant
    }

    with open(PRED_LOG, "a") as f:
        f.write(json.dumps(log) + "\n")
    #   5. retourner {"malignant": ..., "proba_malignant": ..., "model_version": ...}
    return {
        "malignant": prediction,
        "proba_malignant": proba_malignant,
        "model_version": _state["meta"].get("registry_version")
    }



@app.get("/stats")
def stats():
    return {"n_predictions": _state["n"], "n_malignant": _state["n_malignant"]}
