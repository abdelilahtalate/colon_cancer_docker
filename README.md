# 🧬 Colon Cancer Classifier — Two-Container Docker Setup

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                       Docker Compose                         │
│                                                              │
│  ┌─────────────────────┐        ┌──────────────────────────┐ │
│  │  Container 1        │        │  Container 2             │ │
│  │  TRAINER            │        │  INFERENCE (FastAPI)     │ │
│  │                     │        │                          │ │
│  │  - Load CSV         │        │  - Polls for ready flag  │ │
│  │  - Preprocess       │        │  - Loads pipeline.joblib │ │
│  │  - Normalize        │        │  - Serves /predict       │ │
│  │  - Feature select   │        │  - Port 8000             │ │
│  │  - Train LR + CV    │        │                          │ │
│  │  - Save model ──────┼──────▶ model_volume              │ │
│  │  - Write flag       │        │  (shared Docker volume)  │ │
│  │  - Exit             │        │                          │ │
│  └─────────────────────┘        └──────────────────────────┘ │
└──────────────────────────────────────────────────────────────┘
```

**Shared volume** (`model_volume`) contains:
- `pipeline.joblib` — trained sklearn Pipeline bundle
- `metadata.json`  — training metrics & config
- `model_ready.flag` — written last; inference waits for this

---

## 🚀 Quickstart

```bash
# 1. Build and start both containers
docker compose up --build

# Trainer runs first, trains the model (~1–2 min), then exits.
# Inference waits for the ready flag, then starts serving.

# 2. Check API is live
curl http://localhost:8000/health

# 3. View model training metrics
curl http://localhost:8000/model/info

# 4. Make a prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "H55933": 8589.416,
      "R39465": 5468.240,
      "R39465_": 4263.407,
      "R85482": 3200.100
    }
  }'
```

---

## 📡 API Endpoints

| Method | Endpoint         | Description                        |
|--------|------------------|------------------------------------|
| GET    | `/health`        | Liveness + model readiness check   |
| GET    | `/model/info`    | Training metadata & metrics        |
| GET    | `/features`      | Full list of expected gene features|
| POST   | `/predict`       | Predict a single sample            |
| POST   | `/predict/batch` | Predict multiple samples at once   |
| GET    | `/docs`          | Interactive Swagger UI             |
| GET    | `/redoc`         | ReDoc API documentation            |

---

## 📥 Request / Response Examples

### `POST /predict`
**Request:**
```json
{
  "features": {
    "H55933": 8589.416,
    "R39465": 5468.240
  }
}
```
**Response:**
```json
{
  "predicted_class": "Abnormal",
  "predicted_label": 0,
  "probabilities": {
    "Abnormal": 0.823456,
    "Normal": 0.176544
  },
  "confidence": 0.823456
}
```

### `POST /predict/batch`
**Request:**
```json
{
  "samples": [
    {"H55933": 8589.416, "R39465": 5468.240},
    {"H55933": 3230.328, "R39465": 3694.450}
  ]
}
```
**Response:**
```json
{
  "predictions": [
    {"predicted_class": "Abnormal", "predicted_label": 0, ...},
    {"predicted_class": "Normal",   "predicted_label": 1, ...}
  ],
  "count": 2
}
```

---

## 🗂️ Project Structure

```
colon_cancer_docker/
├── docker-compose.yml
│
├── trainer/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── train.py                  ← Full ML pipeline
│   └── colon_cancer_dataset.csv  ← Training data
│
└── inference/
    ├── Dockerfile
    ├── requirements.txt
    └── app.py                    ← FastAPI inference server
```

---

## 🔬 ML Pipeline Summary

| Stage | Method |
|-------|--------|
| Preprocessing | Drop index col · missing-value audit · constant-feature removal |
| Normalisation | `StandardScaler` (fit on train only) |
| Feature Selection Stage 1 | `VarianceThreshold` (bottom 20% variance removed) |
| Feature Selection Stage 2 | `SelectKBest` ANOVA F-test → top 100 genes |
| Feature Selection Stage 3 | `RFE` → top 20 genes |
| Model | `LogisticRegression` + `GridSearchCV` (L1/L2, 6 C values, 5-fold CV) |
| Class imbalance | `class_weight='balanced'` |

---

## 🛠️ Run Trainer Only (re-train)

```bash
docker compose run --rm trainer
```

## Stop Everything

```bash
docker compose down
# Remove shared volume too:
docker compose down -v
```
