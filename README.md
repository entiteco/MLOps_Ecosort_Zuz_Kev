# EcoSort MLOps

Classification d'images de déchets en 6 classes. Interface entre les pôles : [CONTRACT.md](CONTRACT.md).

## Lancer la stack

```bash
cp .env.example .env
docker compose up --build
```

Sur macOS, AirPlay occupe souvent le port 5000 : mettre `MLFLOW_HOST_PORT=5001` dans `.env`.

| Service | URL |
|---|---|
| API (Swagger) | http://localhost:8000/docs |
| UI | http://localhost:8501 |
| MLflow | http://localhost:5000 |

Le modèle versionné est un MobileNetV3-Small quantifié en INT8 (version `1.0.0-int8`). Après
l'avoir remplacé, lancer `docker compose restart api`.

## Développer

Python 3.12 ou plus récent.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest
.venv/bin/ruff check .
```
