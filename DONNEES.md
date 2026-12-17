# Jeu de données Inside Airbnb – quatre destinations, toutes les archives publiques disponibles

Collecte vérifiée le 17/12/2026 sur les catalogues publics Inside Airbnb (site principal et version beta).
Les 20 archives sont fournies au format d'origine listings.csv.gz, classées par destination et date. Elles correspondent à 503 395 observations brutes (un même logement peut apparaître à plusieurs dates).
Sources : https://insideairbnb.com/get-the-data/ et https://beta.insideairbnb.com/get-the-data/.
Données d'origine : Inside Airbnb. Consulter les conditions d'utilisation : https://insideairbnb.com/data-policies/.

## Intégration dans le dépôt
Extraire ce ZIP à la racine du projet airbnb-price-predictor. Les fichiers iront dans data/raw/<destination>/<date>/listings.csv.gz.
L'inventaire CSV et le fichier sources.json donnent chaque URL, date, taille, nombre de lignes et empreinte SHA-256.
Le manifeste sources_disponibles.json fige les 20 sources vérifiées.
Les archives brutes sont volumineuses : éviter de les pousser directement sur GitHub si les limites de dépôt sont atteintes ; conserver le script de téléchargement et le manifeste.
Pour télécharger à nouveau avec le script actualisé : python -m src.download. Pour rechercher de nouvelles dates publiées : python -m src.download --refresh.
Les archives plus anciennes non publiquement accessibles n'ont pas été téléchargées.

Attention : selon le dictionnaire officiel, la définition de price a changé en mars 2026. Les fichiers anciens sont conservés mais doivent être distingués des plus récents au moment de l'entraînement.
https://github.com/inside-airbnb/research-start-here/blob/main/docs/data-dictionary.md
