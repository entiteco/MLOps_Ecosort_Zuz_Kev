# Contrat d'interface EcoSort

Ce document fait foi entre le pôle ML et le pôle Backend/Ops. Toute modification passe
par une pull request relue par les deux.

Les points marqués **(précision)** complètent la spécification initiale là où elle
laissait un choix ouvert ; ils sont à valider ensemble.

## 1. Classes

Ordre des index 0 à 5 : `["cardboard", "glass", "metal", "paper", "plastic", "trash"]`.

## 2. Modèle ONNX

Fichier : `models/model_int8.onnx`, chemin lu dans `MODEL_PATH`
(défaut : `/app/models/model_int8.onnx`).

| Tenseur | Nom | Shape | Type | Contenu |
|---|---|---|---|---|
| Entrée | `input` | `[1, 3, 224, 224]` | float32 | RGB, normalisé ImageNet |
| Sortie | `output` | `[1, 6]` | float32 | logits bruts, l'API applique softmax |

Prétraitement, implémenté dans `src/api/preprocessing.py` :

1. Orientation EXIF appliquée, conversion RGB **(précision)**.
2. Redimensionnement direct en 224x224, bilinéaire Pillow, sans crop **(précision)**.
3. Division par 255.
4. Normalisation mean=`[0.485, 0.456, 0.406]`, std=`[0.229, 0.224, 0.225]`.

Version du modèle **(précision)** : métadonnée ONNX `model_version` (`metadata_props`).
Si elle est absente, l'API utilise `sha256-<12 premiers caractères>` du fichier.

L'API contrôle les noms, la shape et le type au démarrage. Un modèle non conforme n'est
pas chargé et `/health` répond 503.

Modèle de comparaison : `models/model_fp32.onnx`, version non quantifiée, est autorisé dans
Git et dans l'image API pour le benchmark Locust fp32/int8 de la Phase 4. Il est optionnel :
le build de l'image fonctionne sans lui et l'embarque dès qu'il est commité. Il respecte les
mêmes tenseurs et tient dans un seul fichier, sans fichier de poids externe (`.onnx.data`).
L'API sert `model_int8.onnx` par défaut ; le benchmark sélectionne le modèle fp32 avec
`MODEL_PATH=/app/models/model_fp32.onnx`.

## 3. Statistiques de référence

Fichier : `models/reference_stats.json`. Les champs ci-dessous sont calculés sur le jeu
d'entraînement **(précision : format)**.

```json
{
  "model_version": "1.0.0",
  "is_dummy": false,
  "n_samples": 2000,
  "features": {
    "mean_r": {"mean": 0.66, "std": 0.12, "bin_edges": [0.0, 0.1], "bin_counts": [12]}
  },
  "class_distribution": {"cardboard": 0.16}
}
```

- `features` contient `mean_r`, `mean_g`, `mean_b` et `mean_brightness`.
- `bin_edges` compte un élément de plus que `bin_counts` (10 intervalles de 0 à 1).
- `class_distribution` contient les 6 classes.

Extensibilité : le pôle ML (Zuzanna) conserve tous les champs ci-dessus, avec leur nom et leur
format, et peut ajouter des clés. Sont notamment prévus les échantillons de référence
nécessaires aux tests statistiques KS et Chi-2 : RGB, luminosité, confiance et distribution
des classes, calculés sur le jeu de validation ou de test. L'API ne valide pas les clés
supplémentaires et transmet le fichier complet à `compute_drift_report`.

Les statistiques d'image sont calculées après redimensionnement et avant normalisation,
dans [0, 1]. Luminosité : `0.299 R + 0.587 G + 0.114 B` **(précision)**.

## 4. PostgreSQL

Base `ecosort` (tables créées par l'API au démarrage) et base `mlflow`.

`api_users` : `id`, `username` (unique), `api_key` (SHA-256 de la clé, unique),
`created_at`, `is_active`.

`prediction_logs` : `id`, `user_id` (FK `api_users.id`), `created_at`, `model_version`,
`predicted_class`, `confidence`, `latency_ms`, `mean_r`, `mean_g`, `mean_b`,
`mean_brightness`. Les six derniers champs sont des float.

Utilisateurs créés au démarrage : `kevin`, `zuzanna`, `locust_user`. Leurs clés viennent de
`SEED_API_KEY_KEVIN`, `SEED_API_KEY_ZUZANNA` et `SEED_API_KEY_LOCUST_USER`, et sont
réappliquées à chaque démarrage de l'API **(précision)**.

`create_all` ne modifie pas une table existante : un changement de schéma demandera une
migration.

## 5. API HTTP

Authentification par le header `X-API-Key`. Clé absente, invalide ou utilisateur inactif : 401.

| Route | Auth | Réponse |
|---|---|---|
| `GET /health` | non | `{"status": "ok", "model_path": str, "model_loaded": true}` ; 503 si le modèle n'est pas chargé |
| `POST /predict` | oui | voir ci-dessous |
| `GET /usage` | oui | `{"usage": [{"user", "request_count", "avg_latency_ms", "last_request_at"}]}`, tous utilisateurs |
| `GET /drift?limit=500` | oui | rapport de `compute_drift_report` sur les `limit` dernières prédictions |

`POST /predict` reçoit un formulaire multipart avec le champ `file` et retourne :

```json
{
  "predicted_class": "glass",
  "confidence": 0.91,
  "probabilities": {"cardboard": 0.01, "glass": 0.91, "metal": 0.02, "paper": 0.02, "plastic": 0.03, "trash": 0.01},
  "latency_ms": 8.4,
  "model_version": "1.0.0",
  "user": "kevin"
}
```

`latency_ms` mesure l'inférence ONNX seule, sans décodage ni base de données **(précision)**.

Erreurs : 400 image illisible, 413 plus de 10 Mo, 422 champ `file` absent,
503 modèle ou statistiques indisponibles.

## 6. Détection de drift

`src/drift/detector.py` :

```python
def compute_drift_report(reference_stats: dict, prod_records: list[dict]) -> dict: ...
```

- `reference_stats` : contenu de `reference_stats.json`.
- `prod_records` : colonnes de `prediction_logs` sauf `id` et `user_id`, du plus récent au
  plus ancien.
- Retour : le dictionnaire ci-dessous, renvoyé tel quel par `GET /drift`. Il ne contient que
  des types Python natifs. Une valeur non calculable vaut `null`, jamais `NaN`, tant que les
  données d'entrée sont des nombres finis.

Les échantillons de référence sont lus dans la clé `samples` de `reference_stats.json` :
`n_samples`, une liste de valeurs pour `mean_r`, `mean_g`, `mean_b`, `mean_brightness` et
`confidence`, et `predicted_class_counts` (nombre de prédictions par classe). Ils viennent des
jeux de validation et de test.

### Champs de premier niveau

| Champ | Type | Contenu |
|---|---|---|
| `status` | str | `ok` si les tests ont pu être lancés, sinon `pending_implementation` |
| `reason` | str ou null | `null` si `status` vaut `ok`, sinon `insufficient_data` ou `reference_samples_missing` (prioritaire) |
| `drift_detected` | bool ou null | verdict global ; `null` si `status` ne vaut pas `ok` |
| `global_drift_detected` | bool ou null | toujours égal à `drift_detected` |
| `n_records` | int | nombre de prédictions reçues |
| `n_records_same_model` | int | celles dont `model_version` est la version de la référence |
| `n_reference` | int | `samples.n_samples`, 0 si `samples` est absent |
| `min_records` | int | 30, minimum de prédictions pour lancer un test |
| `alpha` | float | 0.05, seuil de chaque test |
| `global_alpha` | float | `alpha / 6` (correction de Bonferroni), seuil du verdict global |
| `features` | dict | drift d'entrée : `mean_r`, `mean_g`, `mean_b`, `mean_brightness` |
| `outputs` | dict | drift de sortie : `confidence`, `predicted_class` |

### Détail de chaque mesure

Toutes les mesures de `features` et `outputs` contiennent :

| Champ | Type | Contenu |
|---|---|---|
| `test` | str | `ks` (Kolmogorov-Smirnov), ou `chi2` pour `predicted_class` |
| `statistic` | float ou null | statistique du test |
| `p_value` | float ou null | p-value du test |
| `drift_detected` | bool ou null | `p_value < alpha` ; `null` si le test n'a pas été lancé |

Mesures `ks` : `reference` et `production` valent `{"mean", "std", "min", "median", "max"}`
(float), ou `null` sans aucune valeur. `reference_mean` et `production_mean` reprennent
leur moyenne.

Mesure `chi2` : `reference` et `production` donnent la fréquence de chaque classe, entre 0 et 1.
Sans prédiction, toutes les fréquences de `production` valent 0. Il n'y a ni `reference_mean`
ni `production_mean`.

### Règles

- Les tests de `features` utilisent toutes les prédictions et demandent
  `n_records >= min_records`.
- Les tests de `outputs` n'utilisent que les prédictions du modèle de référence et demandent
  `n_records_same_model >= min_records`. Sinon, leurs champs `statistic`, `p_value` et
  `drift_detected` valent `null`, même si `status` vaut `ok`.
- Le verdict global est `true` si la plus petite p-value disponible est inférieure à
  `global_alpha`. Une mesure peut donc avoir `drift_detected` à `true` sans alerte globale.
- Les résumés et les fréquences sont fournis même quand les tests ne sont pas lancés.

### Exemple

Extrait : les trois autres mesures `ks` de `features` ont le même format que `mean_r`.

```json
{
  "status": "ok",
  "reason": null,
  "drift_detected": true,
  "global_drift_detected": true,
  "n_records": 120,
  "n_records_same_model": 120,
  "n_reference": 756,
  "min_records": 30,
  "alpha": 0.05,
  "global_alpha": 0.008333333333333333,
  "features": {
    "mean_r": {
      "test": "ks",
      "statistic": 0.134,
      "p_value": 0.0445,
      "drift_detected": true,
      "reference_mean": 0.669,
      "production_mean": 0.674,
      "reference": {"mean": 0.669, "std": 0.0789, "min": 0.309, "median": 0.678, "max": 0.853},
      "production": {"mean": 0.674, "std": 0.0871, "min": 0.39, "median": 0.695, "max": 0.816}
    }
  },
  "outputs": {
    "confidence": {
      "test": "ks",
      "statistic": 0.199,
      "p_value": 0.00046,
      "drift_detected": true,
      "reference_mean": 0.835,
      "production_mean": 0.895,
      "reference": {"mean": 0.835, "std": 0.165, "min": 0.223, "median": 0.906, "max": 0.999},
      "production": {"mean": 0.895, "std": 0.123, "min": 0.384, "median": 0.94, "max": 0.999}
    },
    "predicted_class": {
      "test": "chi2",
      "statistic": 18.5,
      "p_value": 0.00238,
      "drift_detected": true,
      "reference": {"cardboard": 0.163, "glass": 0.187, "metal": 0.181, "paper": 0.226, "plastic": 0.179, "trash": 0.0648},
      "production": {"cardboard": 0.167, "glass": 0.158, "metal": 0.175, "paper": 0.158, "plastic": 0.167, "trash": 0.175}
    }
  }
}
```

## 7. Répartition des fichiers

| Pôle | Chemins |
|---|---|
| ML / Produit (Zuzanna) | `src/training/`, `models/`, `reports/`, `src/ui/app.py`, `src/ui/requirements.txt` |
| Infra / Ops (Kévin) | `src/api/`, `src/ui/Dockerfile`, `infra/`, `load_tests/`, `docker-compose.yml` |
| Commun, relu à deux | `CONTRACT.md`, `src/drift/`, `src/api/preprocessing.py`, `requirements-dev.txt` |

Une branche par tâche, fusion par pull request. Les fichiers `models/*.onnx` sont binaires et
ne peuvent pas être fusionnés : une seule personne les modifie à la fois.
