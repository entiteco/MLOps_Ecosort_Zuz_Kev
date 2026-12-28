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
