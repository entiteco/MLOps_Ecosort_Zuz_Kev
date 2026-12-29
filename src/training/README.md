# Training (pôle ML)

Dossier réservé au pôle ML : entraînement, export ONNX, quantification int8.

Livrables, au format décrit dans [CONTRACT.md](../../CONTRACT.md) :

- `models/model_int8.onnx`
- `models/reference_stats.json`

Pour obtenir les mêmes entrées et statistiques que l'API, importer `load_image`,
`compute_image_stats` et `to_model_input` depuis `src.api.preprocessing`
(dépendances : numpy et Pillow uniquement).

Les dépendances d'entraînement vont dans `src/training/requirements.txt`, pas dans
celles de l'API. MLflow est joignable sur `http://localhost:5000` (ou le port
`MLFLOW_HOST_PORT` du fichier `.env`).

## 1. Préparer le dataset

Depuis la racine du dépôt, dans un environnement Python 3.12 :

```bash
pip install -r src/training/requirements.txt
python -m src.training.download_dataset
```

Le script télécharge TrashNet (`garythung/trashnet`, 43 Mo) et crée un découpage stratifié
70/15/15 dans `data/trashnet/{train,val,test}/<classe>/`. Le tirage est reproductible
(`--seed 42`). La variable `ECOSORT_DATA_DIR` permet de choisir un autre dossier.

Seule l'archive `dataset-resized.zip` est utilisée. Le dépôt Hugging Face contient aussi les
mêmes photos en haute résolution : charger les deux placerait des copies d'une même image
dans l'entraînement et dans le test, ce qui fausserait les scores.

## 2. Entraîner le modèle

```bash
docker compose up -d mlflow
python -m src.training.train
```

Fine-tuning de MobileNetV3-Small pré-entraîné sur ImageNet, sur CPU, CUDA ou Apple MPS selon
la machine. Compter environ 25 minutes sur un processeur de portable. Pour un essai rapide :
`--limit-per-class 12 --epochs 2 --output-dir <dossier temporaire existant>`.

- Les classes rares ont un poids plus fort dans la fonction de perte.
- Le meilleur epoch est choisi sur le F1-macro de validation ; le jeu de test ne sert qu'une
  fois, à la fin.
- MLflow (`MLFLOW_TRACKING_URI`, défaut `http://localhost:5000`) reçoit les hyperparamètres,
  les courbes, la matrice de confusion et le modèle `ecosort-classifier`.

Fichiers produits dans `models/` : `best_model.pt` (non versionné) et `reference_stats.json`.

## 3. Exporter, quantifier et comparer

```bash
python -m src.training.quantize_and_benchmark
```

Le script exporte `models/model_fp32.onnx`, essaie plusieurs méthodes de quantization INT8,
garde la meilleure dans `models/model_int8.onnx` et compare les deux modèles dans
[reports/quantization_benchmark.md](../../reports/quantization_benchmark.md). Il échoue si la
version INT8 perd plus de 0,05 de F1-macro en validation. Il met aussi à jour
`models/reference_stats.json` avec les prédictions du modèle INT8, et enregistre ce modèle dans
le Model Registry de MLflow avec l'alias `production`.

Pour que l'API charge le nouveau modèle : `docker compose restart api`.
