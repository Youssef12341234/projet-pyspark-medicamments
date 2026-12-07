# PharmaPrix Maroc : pipeline Big Data sur les prix des médicaments

Mini-projet « Processus décisionnel Big Data » (EMSI, 5e année IA et Data).

## Problématique
Prédire le prix public de vente (PPV) d'un médicament à partir de sa molécule, sa forme, son dosage,
son conditionnement et son type (princeps/générique), afin de repérer les prix atypiques et d'orienter
la politique de remboursement.

## Données
Référentiel des médicaments (CNOPS), data.gov.ma :
https://data.gov.ma/data/dataset/referentiel-des-medicaments
Copie du fichier : `data/medicaments.csv` (5 917 lignes, 12 colonnes).

## Pipeline (Databricks, Apache Spark)
1. Collecte : CSV déposé dans un Volume Databricks
2. Streaming : Structured Streaming, flux simulé par 6 lots de fichiers (checkpoint, table Delta)
3. Spark SQL : nettoyage, indicateurs, agrégations
4. Spark MLlib : régression du prix (R² 0,76) et classification princeps/générique (précision 77 %)
5. Tables Delta : `predictions_medicaments`, `resultats_metriques`
6. Application Streamlit (Databricks Apps) qui lit ces tables via un SQL Warehouse

## Lancement
1. Importer `notebook/projet_medicaments.ipynb` dans Databricks, déposer `data/medicaments.csv` dans le Volume
   `/Volumes/workspace/default/medicaments/`, puis exécuter le notebook de haut en bas.
2. Créer une application Databricks (Streamlit) avec la ressource SQL Warehouse (clé `sql-warehouse`),
   la relier à ce dépôt, puis déployer. La section 9 du notebook accorde à l'application le droit de lecture.

## Limites
Données d'environ 2014, sans date ni marque ; erreur moyenne du modèle de prix d'environ 60 %
(l'écart de prix est un signal d'alerte, pas un verdict) ; volume modeste (5 917 lignes).