# Données

Dataset : **Telco Customer Churn** (IBM sample data) sur Kaggle
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Téléchargement

Option 1 : Kaggle CLI (nécessite un token API dans ~/.kaggle/kaggle.json)

    kaggle datasets download -d blastchar/telco-customer-churn -p data/raw --unzip

Option 2 : téléchargement manuel puis placer le CSV dans `data/raw/`.

Le fichier s'appelle `WA_Fn-UseC_-Telco-Customer-Churn.csv`.
Il est ignoré par Git (voir `.gitignore`).
