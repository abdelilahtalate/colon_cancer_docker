"""
Container 2 — Inference (FastAPI)
==================================
Waits for the trained pipeline saved by Container 1,
then serves prediction endpoints via FastAPI.

Endpoints
---------
GET  /health          → liveness + model status
GET  /model/info      → metadata about the trained model
POST /predict         → predict a single sample
POST /predict/batch   → predict multiple samples
"""

import os
import json
import time
import logging
from typing import Any

import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [INFERENCE]  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
SHARED_MODEL_DIR = "/shared_model"
MODEL_PATH       = os.path.join(SHARED_MODEL_DIR, "pipeline.joblib")
META_PATH        = os.path.join(SHARED_MODEL_DIR, "metadata.json")
READY_FLAG       = os.path.join(SHARED_MODEL_DIR, "model_ready.flag")

POLL_INTERVAL    = 3    # seconds between readiness checks
MAX_WAIT         = 600  # max seconds to wait for model (10 min)

# ── Global model state ────────────────────────────────────────────────────────
model_bundle: dict | None = None
metadata: dict | None = None


def wait_for_model() -> None:
    """Block until the trainer writes the ready flag, then load the bundle."""
    global model_bundle, metadata

    log.info("Waiting for trainer to finish …")
    elapsed = 0
    while not os.path.exists(READY_FLAG):
        time.sleep(POLL_INTERVAL)
        elapsed += POLL_INTERVAL
        if elapsed % 15 == 0:
            log.info(f"  Still waiting … ({elapsed}s elapsed)")
        if elapsed >= MAX_WAIT:
            raise RuntimeError("Timed out waiting for model. Is the trainer running?")

    log.info("Ready flag detected. Loading model bundle …")
    model_bundle = joblib.load(MODEL_PATH)

    with open(META_PATH) as f:
        metadata = json.load(f)

    log.info(f"  Model loaded from  : {MODEL_PATH}")
    log.info(f"  Classes            : {metadata['classes']}")
    log.info(f"  Test Accuracy      : {metadata['test_accuracy']}")
    log.info(f"  Test ROC-AUC       : {metadata['test_roc_auc']}")
    log.info("Inference API is ready ✅")


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Colon Cancer Classifier",
    description=(
        "Inference API for the Colon Cancer gene-expression classifier.\n\n"
        "**Container 1** trains the Logistic Regression pipeline and saves it "
        "to a shared volume. **Container 2** (this service) loads that model "
        "and serves predictions."
    ),
    version="1.0.0",
)


@app.on_event("startup")
def on_startup():
    wait_for_model()


# ── Pydantic schemas ──────────────────────────────────────────────────────────

class SingleSample(BaseModel):
    """A single sample as a dict of {gene_name: expression_value}."""
    features: dict[str, float]

    @field_validator("features")
    @classmethod
    def must_not_be_empty(cls, v):
        if not v:
            raise ValueError("features dict must not be empty")
        return v

    model_config = {
        "json_schema_extra": {
            "example": {
                "features": {
                    "H55933": 8589.416,
                    "R39465": 5468.240,
                    "R39465_": 4263.407,
                }
            }
        }
    }


class BatchSamples(BaseModel):
    """A list of samples for batch prediction."""
    samples: list[dict[str, float]]

    model_config = {
        "json_schema_extra": {
            "example": {
                "samples": [
                    {"H55933": 8589.416, "R39465": 5468.240},
                    {"H55933": 3230.328, "R39465": 3694.450},
                ]
            }
        }
    }


class PredictionResult(BaseModel):
    predicted_class: str
    predicted_label: int
    probabilities: dict[str, float]
    confidence: float


# ── Helper ────────────────────────────────────────────────────────────────────

def _build_dataframe(features: dict[str, float]) -> pd.DataFrame:
    """
    Align a single features dict to the full feature list the pipeline expects.
    Missing genes are filled with 0.0 (mean-imputed equivalent after scaling).
    """
    feature_names = model_bundle["feature_names"]
    row = {col: features.get(col, 0.0) for col in feature_names}
    return pd.DataFrame([row])


def _predict_df(df: pd.DataFrame) -> list[dict]:
    pipeline = model_bundle["pipeline"]
    le       = model_bundle["label_encoder"]
    classes  = le.classes_

    preds      = pipeline.predict(df)
    proba      = pipeline.predict_proba(df)

    results = []
    for pred, prob in zip(preds, proba):
        prob_dict = {cls: round(float(p), 6) for cls, p in zip(classes, prob)}
        results.append({
            "predicted_label" : int(pred),
            "predicted_class" : str(le.inverse_transform([pred])[0]),
            "probabilities"   : prob_dict,
            "confidence"      : round(float(max(prob)), 6),
        })
    return results


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health():
    """Liveness + readiness check."""
    ready = model_bundle is not None
    return JSONResponse(
        status_code=200 if ready else 503,
        content={
            "status"       : "ready" if ready else "waiting_for_model",
            "model_loaded" : ready,
        },
    )


@app.get("/model/info", tags=["Model"])
def model_info():
    """Return training metadata for the loaded model."""
    if metadata is None:
        raise HTTPException(503, "Model not loaded yet")
    return metadata


@app.post("/predict", response_model=PredictionResult, tags=["Prediction"])
def predict_single(sample: SingleSample):
    """
    Predict class for a **single** gene-expression sample.

    Send a JSON body with a `features` dict mapping gene names to float values.
    Only the genes used during training need to be supplied; any missing genes
    default to 0.0.
    """
    if model_bundle is None:
        raise HTTPException(503, "Model not loaded yet")

    try:
        df = _build_dataframe(sample.features)
        result = _predict_df(df)[0]
        log.info(f"Single prediction → {result['predicted_class']}  "
                 f"(confidence {result['confidence']:.3f})")
        return result
    except Exception as e:
        log.error(f"Prediction error: {e}")
        raise HTTPException(500, f"Prediction failed: {str(e)}")


@app.post("/predict/batch", tags=["Prediction"])
def predict_batch(batch: BatchSamples):
    """
    Predict classes for a **list** of gene-expression samples.

    Returns a list of prediction results in the same order as the input.
    """
    if model_bundle is None:
        raise HTTPException(503, "Model not loaded yet")
    if not batch.samples:
        raise HTTPException(422, "samples list must not be empty")

    try:
        feature_names = model_bundle["feature_names"]
        rows = [{col: s.get(col, 0.0) for col in feature_names}
                for s in batch.samples]
        df = pd.DataFrame(rows)
        results = _predict_df(df)
        log.info(f"Batch prediction → {len(results)} samples processed")
        return {"predictions": results, "count": len(results)}
    except Exception as e:
        log.error(f"Batch prediction error: {e}")
        raise HTTPException(500, f"Batch prediction failed: {str(e)}")


@app.get("/features", tags=["Model"])
def list_features():
    """Return the list of expected gene feature names."""
    if model_bundle is None:
        raise HTTPException(503, "Model not loaded yet")
    return {
        "feature_names" : model_bundle["feature_names"],
        "total_features": len(model_bundle["feature_names"]),
    }
