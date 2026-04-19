# MLE Practice with Titanic Survival Prediction API

End-to-end MLE portfolio project: a RandomForest model trained on the Titanic dataset and served as a FastAPI REST API. Containerized with Docker and deployed via GitHub Actions CI.

## Stack

- **Model:** scikit-learn `RandomForestClassifier`
- **Serving:** FastAPI + Uvicorn
- **Packaging:** Docker
- **CI:** GitHub Actions
- **Deploy target:** Railway / Render (free tier)

## Project layout

```
mle_practice/
├── app/
│   ├── __init__.py
│   └── main.py              # FastAPI app (POST /predict)
├── tests/
│   └── test_api.py          # end-to-end test against /predict
├── .github/workflows/
│   └── ci.yml               # install + test + docker build
├── train.py                 # trains model, writes model.pkl
├── requirements.txt
├── Dockerfile
├── .gitignore
└── README.md
```

## Run locally

```bash
# 1. Create a virtualenv and install deps
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Train the model (writes model.pkl to repo root)
python train.py

# 3. Serve the API
uvicorn app.main:app --reload --port 8000

# 4. Hit the endpoint
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "pclass": 3,
    "sex": "male",
    "age": 22,
    "sibsp": 1,
    "parch": 0,
    "fare": 7.25,
    "embarked": "S"
  }'
```

## Run tests

```bash
pytest
```

## Run with Docker

```bash
docker build -t titanic-api .
docker run -p 8000:8000 titanic-api
```

The Dockerfile trains the model at build time so the image ships ready-to-serve.

## API

### `GET /health`
Liveness check. Returns `{"status": "ok"}`.

### `POST /predict`

Request body:

| field    | type   | notes                              |
|----------|--------|------------------------------------|
| pclass   | int    | 1, 2, or 3                         |
| sex      | str    | `"male"` or `"female"`             |
| age      | float  | years                              |
| sibsp    | int    | siblings/spouses aboard            |
| parch    | int    | parents/children aboard            |
| fare     | float  | ticket fare                        |
| embarked | str    | `"S"`, `"C"`, or `"Q"`             |

Response:

```json
{"survived": 1, "probability": 0.73}
```
