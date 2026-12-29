# Benchmark de quantization : FP32 vs INT8

Modèle : MobileNetV3-Small, version 1.0.0. Rapport généré par `python -m src.training.quantize_and_benchmark`.

| Mesure | FP32 | INT8 | Écart |
|---|---|---|---|
| Taille (Mo) | 6.11 | 1.85 | -4.25 |
| Accuracy (%) | 93.65 | 92.33 | -1.32 |
| F1-macro | 0.9354 | 0.9239 | -0.0115 |
| Latence moyenne (ms) | 5.96 | 11.15 | +5.19 |
| Latence médiane (ms) | 4.65 | 9.87 | +5.22 |
| Latence P95 (ms) | 13.32 | 23.79 | +10.47 |
| Latence médiane, 1 thread (ms) | 8.00 | 8.07 | +0.06 |

- Taux de compression : 3.29x
- Facteur d'accélération (latence médiane) : 0.47x (0.99x sur 1 thread). Au-dessous de 1x, la version INT8 est plus lente.

## Choix de la méthode

Méthodes comparées sur le jeu de validation. La meilleure en F1-macro est retenue : `static_partial_minmax`. Le script échoue si elle perd plus de 0.05 de F1-macro face au modèle FP32 (0.9179).

- `static_full` et `dynamic` quantifient tout le réseau : la qualité s'effondre.
- `static_partial_*` gardent en FP32 les blocs 0 à 3 et les fonctions d'activation. Une analyse couche par couche a montré que les premières convolutions produisent des valeurs trop étalées pour 8 bits. Ces blocs contiennent très peu de poids : la taille du fichier ne change presque pas.
- Contrepartie : les conversions entre FP32 et INT8 autour des activations coûtent du temps, ce qui limite ou annule le gain de vitesse sur un modèle aussi petit.

| Méthode | F1-macro (validation) | Latence médiane (ms) | Taille (Mo) |
|---|---|---|---|
| `static_full` | 0.2963 | 5.87 | 1.87 |
| `static_partial_minmax` | 0.8972 | 6.59 | 1.85 |
| `static_partial_percentile` | 0.8964 | 6.61 | 1.85 |
| `dynamic` | 0.0804 | 51.10 | 1.71 |

## Protocole

- Qualité mesurée sur le jeu de test complet (378 images), qui n'intervient ni dans l'entraînement ni dans le choix de la méthode.
- Calibration statique : 180 images d'entraînement.
- Latence : 300 inférences d'une image par modèle après échauffement, inférence ONNX seule, modèles mesurés en alternance.
- Machine : Intel64 Family 6 Model 186 Stepping 2, GenuineIntel, 16 processeurs logiques, Windows, ONNX Runtime 1.32.0, CPU uniquement.
- La latence dépend du processeur : le gain est à remesurer sur la VM de production.

## Limite

TrashNet contient des photos presque identiques d'un même objet. Au moins 7 des 378 images de test ont une quasi-jumelle dans l'entraînement, ce qui peut avantager légèrement les deux modèles.
