# Défi 1 : Prédiction de la bactériémie

Prédire si l'hémoculture d'un patient sera **positive (bactériémie)** ou négative, à partir de
51 variables : âge, sexe et analyses de sang.

Données : 11 753 patients avec suspicion de bactériémie, Hôpital général de Vienne (2006-2010).
Seulement **8 %** des hémocultures sont positives et 73 % des patients ont au moins une valeur
manquante. Les données ne sont pas incluses, voir [`data/README.md`](data/README.md).


## Contenu du dépôt

```
.
├── bacteriemie_modeles_classiques.ipynb   # 5 modèles + Super Learner + Soft Voting
├── bacteriemie_pytorch.ipynb              # Réseau de neurones (PyTorch)
├── figures/
├── data/README.md
└── requirements.txt
```

## Démarche commune

1. **Nettoyage** : valeurs impossibles remplacées par NaN (hématocrite à 0 %, potassium > 10 mmol/L).
2. **Découpage** : 80 % apprentissage, 20 % test interne (stratifié, même découpage dans les deux notebooks).
3. **Prétraitement** : scaler puis imputation par la médiane avec indicateurs de valeur manquante
   (dans cet ordre, les indicateurs restent à 0/1), et choix du scaler
   parmi `StandardScaler`, `MinMaxScaler`, `RobustScaler` et `QuantileTransformer`
   (c'est `QuantileTransformer` qui gagne dans les deux notebooks).
4. **Réglages** en validation croisée stratifiée à 5 plis, avec l'AUC-PR comme score.
5. **Seuil de décision** choisi pour maximiser le F1 en validation croisée. Le seuil par défaut de 0,5
   ne détecte presque aucun malade.
6. **Évaluation** une seule fois sur le test interne, puis réentraînement sur tous les patients et
   prédiction du fichier de test.

## Notebook 1 : modèles classiques et méta-modèles

Régression logistique, KNN, random forest, XGBoost et LightGBM, réglés par `GridSearchCV`.
Ils sont ensuite combinés par un **Super Learner** (stacking) et un **Soft Voting**, avec un modèle
par famille : régression logistique (linéaire), KNN (voisins) et LightGBM (boosting).

| Modèle | Seuil | F1 (validation croisée) | F1 (test) | AUC-ROC (test) |
|---|---|---|---|---|
| **Super Learner** | 0,15 | **0,360** | 0,359 | 0,776 |
| Soft Voting | 0,16 | 0,354 | 0,353 | 0,776 |
| Random forest | 0,18 | 0,346 | 0,340 | 0,753 |
| Régression logistique | 0,16 | 0,343 | 0,339 | 0,770 |
| LightGBM | 0,18 | 0,343 | 0,363 | 0,771 |
| XGBoost | 0,15 | 0,342 | 0,346 | 0,778 |
| KNN | 0,12 | 0,311 | 0,295 | 0,750 |

![Comparaison des modèles](figures/comparaison_modeles.png)

Le modèle final est choisi sur le F1 en validation croisée, et non sur le test : c'est le
**Super Learner**, avec un seuil de 0,15. Sur le test interne (2 351 patients, dont 189 bactériémies),
il obtient une sensibilité de 0,376, une spécificité de 0,937, une VPP de 0,343 et une VPN de 0,945.

![Matrice de confusion](figures/matrice_confusion.png)

Sortie : `predictions_modeles.csv` (`ID`, `pred`).

## Notebook 2 : réseau de neurones (PyTorch)

Réseau à 2 couches cachées (ReLU), perte `BCEWithLogitsLoss`, optimiseur Adam, 20 époques,
mini-lots de 64. La boucle de validation croisée est écrite à la main (scaler puis imputation,
réappris dans chaque pli).

Meilleurs réglages : 32 puis 16 neurones, `weight_decay = 0,01`, `pos_weight = 1`.

| | Validation croisée | Test interne |
|---|---|---|
| F1 | 0,344 | 0,329 |
| Précision | 0,308 | 0,307 |
| Rappel | 0,391 | 0,354 |
| AUC-ROC | 0,776 | 0,768 |

![Courbe d'apprentissage](figures/courbe_apprentissage_pytorch.png)

Sur ces données tabulaires (environ 12 000 patients), le réseau (F1 0,344 en validation croisée) fait
aussi bien que les meilleurs modèles classiques pris seuls (0,343 à 0,346), mais moins bien que le
Super Learner (0,360).

Sortie : `predictions_pytorch.csv` (`ID`, `pred`).

## Consulter les notebooks

Les notebooks sont enregistrés avec leurs résultats : les tableaux, les graphiques et les scores
s'affichent directement sur GitHub, sans rien exécuter.

Les données du défi ne sont pas partagées dans ce dépôt (voir [`data/README.md`](data/README.md)),
donc les notebooks ne peuvent pas être réexécutés tels quels. Les bibliothèques utilisées sont
listées dans [`requirements.txt`](requirements.txt).
