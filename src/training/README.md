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
