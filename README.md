# Mood Meter: CNN Image Classifier

A convolutional neural network that tells whether a face in a photo looks **happy** or **sad**.
The project includes a reproducible training pipeline, a FastAPI inference service, and a React
web app, all packaged with Docker.

The project started as a single Colab notebook (kept in [`notebooks/`](notebooks/)). This
repository turns it into a full application without changing the model architecture.

## Architecture

```
┌──────────────┐   /api/*    ┌──────────────────┐   load once   ┌──────────────────────┐
│  React app   │ ──────────▶ │  FastAPI service │ ◀──────────── │ models/              │
│  (nginx)     │ ◀────────── │  /api/v1/predict │               │  imageclassifier.keras│
└──────────────┘    JSON     └──────────────────┘               │  metadata.json       │
                                                                └──────────▲───────────┘
                                                                           │ writes
                                                     ┌─────────────────────┴──────┐
                                                     │ ml/ training pipeline      │
                                                     │ python -m ml.train         │
                                                     └────────────────────────────┘
```

## Project structure

```
.
├── ml/                      Training and evaluation pipeline
│   ├── config.py            Constants and TrainConfig
│   ├── data.py              Image validation, stratified split, tf.data pipeline
│   ├── model.py             CNN architecture
│   ├── metrics.py           Accuracy, precision, recall, F1, ROC AUC (NumPy)
│   ├── train.py             CLI: train, evaluate, write artifacts
│   ├── evaluate.py          CLI: re-evaluate a saved model on the held-out split
│   └── tests/
├── backend/                 FastAPI inference service
│   ├── app/
│   │   ├── main.py          App factory, lifespan model loading, CORS
│   │   ├── config.py        Settings from environment variables
│   │   ├── schemas.py       Request and response models
│   │   ├── api/routes.py    /health, /model, /predict
│   │   └── services/classifier.py   Preprocessing and inference
│   ├── tests/
│   └── Dockerfile
├── frontend/                React + TypeScript + Vite web app
│   ├── src/
│   │   ├── api/client.ts    Typed API client
│   │   ├── components/      Dropzone, MoodGauge, ResultPanel, StatusBadge
│   │   └── styles/
│   ├── nginx.conf           Serves the app and proxies /api to the backend
│   └── Dockerfile
├── notebooks/               The original exploratory notebook
├── data/                    Dataset goes here (not committed; see data/README.md)
├── models/                  Trained artifacts (not committed)
├── docker-compose.yml
├── Makefile
└── .github/workflows/ci.yml
```

## Model

| | |
|---|---|
| Input | 256 × 256 RGB, scaled to [0, 1] |
| Layers | Conv(16) → Pool → Conv(32) → Pool → Conv(16) → Pool → Dense(256) → Dense(1, sigmoid) |
| Parameters | 3.7 M |
| Output | Probability of `sad`; label is `sad` when p > 0.5 |
| Training | Adam (lr 1e-3), binary cross-entropy, early stopping on validation loss |
| Data | 303 web images in two class folders |

## Results

Train the model with `python -m ml.train` to fill in this table. The script writes the
numbers to `models/metrics.json`.

| Model | Test accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Majority-class baseline | _pending_ | – | – | – | – |
| CNN (this repo) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |

**Why the notebook's 100% is not reported here.** In the notebook, the data was loaded with
`image_dataset_from_directory`, which reshuffles on every pass. Splitting that dataset with
`take()` and `skip()` therefore gives different, overlapping train, validation and test batches
each epoch, so the test set contained training images. The pipeline here splits once at the
file level, stratified by class with a fixed seed, and saves the split to `models/split.json`.
Evaluation always uses those held-out files.

Other fixes from the notebook:

- The notebook tested images with `cv2.imread`, which returns BGR, while the model was trained
  on RGB. The API decodes images to RGB with Pillow.
- `imghdr`, used for cleaning, was removed in Python 3.13. Pillow now checks that each image is valid.
- Typo fix: `set_memory_growth(gpu, true)` is now `True`.

## Quick start

### Docker

```bash
# 1. Put the dataset in data/raw/happy and data/raw/sad, then train
pip install -r ml/requirements.txt
python -m ml.train --data-dir data/raw --output-dir models

# 2. Start the app
docker compose up --build
```

Open http://localhost:8080. The API documentation is at http://localhost:8080/api/docs.

If you already have `imageclassifier.h5` from the notebook, copy it into `models/` and run
`MODEL_FILE=imageclassifier.h5 docker compose up --build`. Without `metadata.json`, the API
uses the notebook's defaults.

### Local development

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows
# source .venv/bin/activate                            # macOS / Linux
pip install -r backend/requirements-dev.txt -r ml/requirements.txt

uvicorn app.main:app --app-dir backend --reload --port 8000   # terminal 1
cd frontend && npm install && npm run dev                      # terminal 2
```

Open http://localhost:5173. Vite sends `/api` requests to port 8000.

## API

| Method | Path | Description |
|---|---|---|
| GET | `/api/v1/health` | `status: ok` when a model is loaded, `degraded` otherwise |
| GET | `/api/v1/model` | Model version, class names, input size, threshold, test metrics |
| POST | `/api/v1/predict` | Multipart upload with a `file` field; returns the label and probabilities |

```bash
curl -F "file=@face.jpg;type=image/jpeg" http://localhost:8000/api/v1/predict
```

```json
{
  "label": "sad",
  "confidence": 0.83,
  "probabilities": { "happy": 0.17, "sad": 0.83 },
  "latency_ms": 41.7
}
```

| Status | When |
|---|---|
| 400 | Empty or unreadable image |
| 413 | File larger than `MAX_UPLOAD_MB` (default 5) |
| 415 | Not a JPEG, PNG, BMP or WebP file |
| 503 | No model loaded |

## Configuration

Set these as environment variables or in `.env`. All settings are listed in
[`.env.example`](.env.example).

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_PATH` | `models/imageclassifier.keras` | Model file (`.keras` or `.h5`) |
| `METADATA_PATH` | `models/metadata.json` | Class names, input size, threshold |
| `MAX_UPLOAD_MB` | `5` | Upload size limit |
| `CORS_ORIGINS` | `["http://localhost:5173", "http://localhost:8080"]` | Allowed browser origins |
| `LOG_LEVEL` | `INFO` | Log level |

## Training options

```bash
python -m ml.train --help
python -m ml.train --data-dir data/raw --epochs 50 --batch-size 32 --seed 42
python -m ml.evaluate --model-dir models      # re-score a saved model
```

Training writes these files to `models/`:

| File | Contents |
|---|---|
| `imageclassifier.keras` | Weights from the epoch with the best validation loss |
| `metadata.json` | Settings the API needs to serve the model |
| `split.json` | Train, validation and test file lists |
| `metrics.json` | Validation and test metrics, plus the majority-class baseline |
| `history.json` | Loss and accuracy for each epoch |

TensorFlow has no GPU support on native Windows. Train on Colab, Kaggle or WSL2 for GPU speed.

## Tests

```bash
cd backend && pytest tests         # API and inference (uses a fake model, no TensorFlow)
pytest ml/tests                    # data split, metrics, 1-epoch training smoke test
cd frontend && npm test            # UI behaviour with a mocked API
```

CI runs all three suites, the linters and a Docker build on every pull request.

## Limitations

- The dataset is small (303 images) and scraped from the web. Results will vary a lot between
  splits, and the model learns from the image search results, not from labelled facial
  expressions.
- The model sees the whole image. It does not detect faces first, so the background and
  colour of a photo can affect the prediction.
- Two classes only. A face that is neither happy nor sad still gets one of the two labels.
