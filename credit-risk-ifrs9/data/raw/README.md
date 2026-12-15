# Données brutes

Le fichier Lending Club n'est pas versionné (≈ 1,6 Go). Pour l'obtenir :

1. Télécharger le jeu **Lending Club Loan Data** sur Kaggle (`wordsforthewise/lending-club`) :
   `kaggle datasets download -d wordsforthewise/lending-club` (CLI Kaggle) ou depuis le site.
2. Extraire `accepted_2007_to_2018Q4.csv` (ou `.csv.gz`, DuckDB lit les deux) dans ce dossier.
3. Lancer : `python -m creditrisk.pipeline --raw data/raw/accepted_2007_to_2018Q4.csv`

Seul le fichier des prêts acceptés est utilisé (pas `rejected_*`). Vérifie le nom exact du fichier après extraction.
