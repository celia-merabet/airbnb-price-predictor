<<<<<<< HEAD

# Nuit juste — Projet IA/ML : estimation du prix d'une nuit Airbnb

**École : IPSSI · Projet Machine Learning**


**Membres : Celia Merabet , **Abderrahmane Karim RAKEM****

Application Streamlit utilisant un vrai modèle de régression entraîné sur des annonces réelles de Paris et de Lyon. Projet pédagogique indépendant d'Airbnb.

## Démarrage rapide (Mac / VS Code)

Prérequis : Python **3.12** recommandé (pas Python 3.14/3.15 pour éviter les incompatibilités), Git et VS Code. Ouvrir un terminal dans le dossier contenant ce README.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

Ouvrir http://localhost:8501. Le modèle entraîné et les données nettoyées sont déjà inclus : aucun téléchargement nécessaire pour la première démo. Si `python3.12` est introuvable, installer Python 3.12 via python.org (ou Homebrew : `brew install python@3.12`).

### Reproduire les résultats

```bash
# Facultatif si les données nettoyées fournies suffisent :
python -m src.download
python -m src.preprocessing

# Entraîner et évaluer le modèle
python -m src.train
python -m src.eda
python -m pytest -q
python -m streamlit run app/app.py
```

Le téléchargement brut représente plusieurs dizaines de Mo et nécessite Internet. Si l'archive datée n'est plus disponible : télécharger les fichiers détaillés `listings.csv.gz` de la page source et les placer dans `data/raw/paris.csv.gz` et `data/raw/lyon.csv.gz`. Documenter les dates de remplacement. Les métriques et la présentation fournie se rapportent aux instantanés initiaux.

### Notebooks

```bash
python -m jupyter notebook
```

Ouvrir les quatre notebooks dans l'ordre. Ils importent les mêmes fonctions Python que l'application. Le notebook 01 télécharge les fichiers bruts; ils sont facultatifs pour l'application préentraînée.

## Problématique

Prédire le coût par nuit en euros d'un logement d'après ses caractéristiques. C'est une régression supervisée : les annonces possèdent une valeur numérique cible `price`. Depuis mars 2026, la source définit ce prix comme le coût moyen par nuit du prochain séjour disponible (frais compris), et non le revenu net de l'hôte. Le symbole dollar dans l'export est un artefact; les prix français sont en euros.

## Données et sources

- [Inside Airbnb – Get the Data](https://insideairbnb.com/get-the-data/) : données Paris du 16/09/2026 et Lyon du 17/09/2026.
- [Dictionnaire officiel](https://github.com/inside-airbnb/research-start-here/blob/main/docs/data-dictionary.md) : sens des colonnes et changement de définition du prix.
- Les URLs exactes et empreintes SHA-256 sont conservées dans `data/raw/sources.json`. Données traitées : sélection, conversion et filtre; attribution à Inside Airbnb (CC BY 4.0).
- Aucun nom d'hôte, identifiant ni description d'annonce n'est conservé dans le fichier nettoyé.

| Ville | Annonces initiales | Prix absent | Prix hors périmètre | Annonces exploitables |
| ----- | -----------------: | ----------: | --------------------: | --------------------: |
| Paris |             77 149 |      33 612 |                 1 548 |                41 989 |
| Lyon  |              9 201 |       4 132 |                    12 |                 5 057 |
| Total |             86 350 |      37 744 |                 1 560 |                47 046 |

Aucun identifiant en double détecté. Le périmètre expérimental fixe de 20 à 1 000 € par nuit limite les valeurs extrêmes et définit la population évaluée. La suppression des prix manquants peut introduire un biais de sélection. Les prix de luxe et les logements sans prix disponible sont hors périmètre.

## Variables

| Groupe       | Colonnes                                | Justification                     |
| ------------ | --------------------------------------- | --------------------------------- |
| Localisation | city, neighbourhood_cleansed            | Variations géographiques         |
| Type         | room_type, property_type                | Offre et niveau d'intimité       |
| Capacité    | accommodates, bedrooms, beds, bathrooms | Taille et confort                 |
| Conditions   | minimum_nights                          | Restrictions de séjour           |
| Avis         | number_of_reviews, review_scores_rating | Historique disponible, facultatif |
| Cible        | price                                   | Prix par nuit (€)                |

Le prix et les autres colonnes dérivées du prix sont exclus des features. Pour un nouveau logement, le nombre d'avis vaut 0 et la note est manquante. Les valeurs numériques incohérentes sont traitées comme manquantes; les médianes et catégories fréquentes sont apprises uniquement sur l'entraînement. Le OneHotEncoder gère les catégories inconnues et rares. Les salles de bain sont extraites du texte lorsque la colonne numérique est absente.

## Architecture

```
Inside Airbnb → download.py → preprocessing.py → listings_clean.csv.gz
                                          ↓
                         train.py : split et pipelines sklearn
                                          ↓
                        best_model.joblib + metrics.json
                                          ↓
                        predict.py → Streamlit (app/app.py)
```

## Entraînement et résultats

Split stratifié par ville, graine 42 : 28 227 train (60 %), 9 409 validation (20 %), 9 410 test (20 %). Chaque modèle est entraîné sur le train et comparé sur validation. Le plus faible MAE détermine le gagnant; il est réentraîné sur train + validation, puis évalué une seule fois sur test. Les transformations font partie du Pipeline. Les hyperparamètres sont fixés à l'avance, sans recherche sur le test.

| Modèle                          | MAE validation (€) | RMSE validation (€) |  R² validation |
| -------------------------------- | ------------------: | -------------------: | --------------: |
| Médiane (baseline)              |              129,88 |               191,27 |          -0,092 |
| Régression simple               |              109,32 |               152,59 |           0,305 |
| Régression multiple             |               90,96 |               131,27 |           0,486 |
| Random Forest                    |               79,67 |               119,90 |           0,571 |
| Gradient Boosting (histogrammes) |     **76,15** |     **115,79** | **0,600** |

**Test indépendant — Gradient Boosting :** MAE 75,75 €, RMSE 116,11 €, R² 0,602. MAE Lyon : 40,63 € (1 011 annonces), Paris : 79,98 € (8 399). Le R² est la proportion de variance expliquée, pas un taux de prédictions exactes. La MAE est une erreur moyenne, pas une marge garantie pour chaque annonce.

### Limites et améliorations

- Données d'une période ponctuelle; saisonnalité, événements et équipements non détaillés.
- Déséquilibre Paris/Lyon, prix manquants et périmètre limité : généralisation non garantie.
- Prix affiché pour un séjour disponible, pas revenu net ni tarif optimal garanti.
- Split aléatoire par annonce : une validation temporelle ou groupée par hôte serait un meilleur contrôle futur.
- Les prédictions sont ramenées à 0 si elles sont négatives. Pas d'intervalle de confiance individuel.
- Perspectives : collecte multi-dates, validation temporelle, nouvelles features et analyse d'erreurs.

## Arborescence

```text
airbnb-price-predictor/
├── app/app.py
├── src/{download,preprocessing,train,eda,predict}.py
├── data/raw/sources.json
├── data/processed/listings_clean.csv.gz
├── models/best_model.joblib
├── notebooks/01_collecte.ipynb ... 04_machine_learning.ipynb
├── reports/{metrics.json,model_comparison.csv,cleaning.json,figures/}
├── tests/test_project.py
├── presentation.pptx
├── GUIDE_RECORDING.md
├── requirements.txt
└── README.md
```

## Dépôt GitHub

Créer un repo **vide et public** nommé `airbnb-price-predictor` depuis GitHub, puis exécuter :

```bash
git init
git add .
git commit -m "Projet IA ML estimation prix Airbnb"
git branch -M main
git remote add origin https://github.com/VOTRE-COMPTE/airbnb-price-predictor.git
git push -u origin main
```

Remplacer VOTRE-COMPTE par le vrai pseudo. Partager le lien du dépôt et le lien du recording. Un seul membre dépose les livrables. Regarder la vidéo complète avant envoi et vérifier l'accès public au repo et les permissions du lien vidéo.
======================================================================================================================================================================================================================================================

# airbnb-price-predictor

>>>>>>> 48dbf24b4009113ccb4f4808dcfd96f1aebf1c6e
>>>>>>>
>>>>>>
>>>>>
>>>>
>>>
>>
