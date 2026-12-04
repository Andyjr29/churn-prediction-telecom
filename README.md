# Prédiction de churn client - Télécoms

[![CI](https://github.com/Andyjr29/churn-prediction-telecom/actions/workflows/ci.yml/badge.svg)](https://github.com/Andyjr29/churn-prediction-telecom/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://churn-prediction-telecom-bymsja.streamlit.app/)

Un modèle qui estime, pour chaque client d'un opérateur télécom, sa probabilité de départ, décide s'il vaut la peine de le contacter pour une campagne de rétention et explique pourquoi. Le projet va de l'analyse des données jusqu'à une application en ligne, une API testée et un conteneur Docker.

**Application en ligne** : https://churn-prediction-telecom-bymsja.streamlit.app/

<p align="center">
  <img src="images/dashboard-0.png" width="48%" alt="Dashboard Streamlit, capture 1 sur 4">
  <img src="images/dashboard-1.png" width="48%" alt="Dashboard Streamlit, capture 2 sur 4">
</p>
<p align="center">
  <img src="images/dashboard-2.png" width="48%" alt="Dashboard Streamlit, capture 3 sur 4">
  <img src="images/dashboard-3.png" width="48%" alt="Dashboard Streamlit, capture 4 sur 4">
</p>

---

## Le problème

Garder un client coûte moins cher que d'en acquérir un nouveau, mais une campagne de rétention a un coût : contacter un client qui serait resté de toute façon est de l'argent perdu. La question n'est donc pas « quel modèle est le plus précis », mais **« quels clients faut-il contacter pour que la campagne rapporte de l'argent ? »**

Règle de décision utilisée dans tout le projet : un client est contacté si

```
probabilité de départ  >  coût du contact / (taux de succès x valeur vie client)
```

Avec les hypothèses retenues (valeur vie client 200, taux de succès 30 %, coût du contact 20), le seuil vaut **1/3**.

## Résultats

| Indicateur (jeu de test, 1 409 clients) | Valeur |
|---|---|
| PR-AUC | 0,630 (plancher d'un modèle sans information : 0,265) |
| ROC-AUC | 0,840 |
| Clients contactés au seuil de rentabilité | 494 sur 1 409 |
| Rappel (départs détectés) | 71 % |
| Précision (contacts utiles) | 54 % |
| Gain net de la campagne | 6 080 |
| ROI de la campagne | 62 % |
| Part du gain maximal théorique capturée | 41 % |

Repères sur le même jeu de test : contacter tout le monde donne **-5 740**, un modèle parfait qui ne contacterait que les vrais futurs partants donnerait **+14 960**.

Les probabilités sont bien calibrées sur le jeu de test (score de Brier de 0,139) :

| Probabilité moyenne prédite | 0,016 | 0,067 | 0,187 | 0,404 | 0,665 |
|---|---|---|---|---|---|
| Départ observé | 0,011 | 0,071 | 0,217 | 0,369 | 0,660 |

> Le gain, le ROI et le seuil reposent sur trois **hypothèses** (valeur vie client, taux de succès, coût du contact). Le dashboard permet de les modifier et de voir le résultat bouger. Le jeu de données ne précise pas sa devise : les montants sont exprimés en unités monétaires supposées.

## Ce que disent les données

Le jeu de données Telco Customer Churn contient 7 043 clients et 21 variables, avec **26,5 % de départs**.

- **L'ancienneté** est le premier facteur : 52,9 % de départs entre 0 et 6 mois, contre 9,5 % après 48 mois.
- **Le contrat** pèse autant : 42,7 % de départs en contrat mensuel, 11,3 % à un an, 2,8 % à deux ans.
- **L'internet** : la fibre se situe autour de 42 % de départs, les clients sans internet autour de 7 %.
- Les clients avec internet mais sans service de protection (sécurité en ligne, sauvegarde, protection des appareils, support technique) partent beaucoup plus : 56,9 % sur les clients d'entraînement, contre 7,2 % pour les clients sans internet.

Contributions dans le modèle final (SHAP, en log-odds) :

| Variable | Poids moyen | Lecture |
|---|---|---|
| `tenure` | 0,715 | plus l'ancienneté est élevée, plus le risque baisse |
| `Contract` | 0,514 | mensuel : +0,47 (cotes x1,60) ; deux ans : -0,87 (cotes x0,42) |
| `InternetService` | 0,393 | fibre : +0,45 (x1,56) ; DSL : -0,47 (x0,63) |

Ces trois variables arrivent en tête, et les cinq premières portent 65 % du poids total.

## Démarche et décisions

**1. Aucune fuite de données.** Le découpage train/test (80 / 20, stratifié) est fait avant tout apprentissage. Imputation, standardisation et encodage sont ajustés sur le train uniquement, dans un pipeline scikit-learn. Les seuils de décision sont choisis sans toucher au jeu de test.

**2. Les bonnes métriques.** Avec 26,5 % de départs, un modèle qui prédit « personne ne part » aurait environ 73 % de réussite. L'accuracy n'est donc pas utilisée : les modèles sont comparés au PR-AUC en validation croisée à 5 plis.

**3. Un modèle simple retenu, après comparaison.**

| Modèle | PR-AUC (validation croisée) |
|---|---|
| Plancher naïf | 0,265 |
| Régression logistique, 23 variables | 0,661 (± 0,014) |
| XGBoost par défaut | 0,663 (± 0,021) |
| XGBoost réglé (30 essais) | 0,669 (± 0,022) |
| **Régression logistique, 16 variables (retenue)** | **0,660 (± 0,018)** |

L'avantage de XGBoost (+0,008) est inférieur aux écarts-types : il n'est pas établi. Les deux modèles ont le même score de Brier (0,134). La régression logistique est retenue : à performance équivalente, elle est plus simple et ses contributions sont exactes.

**4. Des résultats négatifs documentés.**
- Cinq variables construites à la main (nombre de services, nombre de services de protection, écart de prix, paiement automatique, client récent) n'améliorent le score ni en régression logistique ni avec XGBoost. Trois d'entre elles sont des sommes de colonnes déjà présentes. Elles sont retirées.
- `TotalCharges` et `MonthlyCharges` sont retirées : une première lecture SHAP donnait des signes contradictoires (une mensualité plus élevée réduisait le risque pendant qu'un cumul plus élevé l'augmentait) à cause de la colinéarité. Sans elles, le PR-AUC en validation croisée est inchangé (0,660 contre 0,6615) et la lecture redevient cohérente avec l'analyse exploratoire.
- La variable `gender`, sans aucun signal, est exclue.

**5. Qualité des données.** Onze valeurs de `TotalCharges` sont vides : ce sont les clients sans ancienneté, qui n'ont encore rien payé.

## Architecture

```
Données Kaggle ──▶ Nettoyage + pipeline ──▶ Régression logistique ──▶ API FastAPI ──▶ Docker
 (non versionnées)  (scikit-learn)           (16 variables)       └─▶ Dashboard Streamlit
```

```
churn-prediction-telecom/
├── notebooks/
│   ├── 01_eda.ipynb                   Analyse exploratoire
│   ├── 02_feature_engineering.ipynb   Nettoyage et variables métier
│   ├── 03_baseline.ipynb              Baseline, ablation, seuils de décision
│   ├── 04_xgboost.ipynb               XGBoost, calibration, comparaison
│   ├── 05_interpretation.ipynb        Choix du modèle final, SHAP
│   ├── 06_api.ipynb                   API, tests, latence, Docker, CI
│   └── 07_dashboard.ipynb             Dashboard Streamlit
├── src/
│   ├── config.py                      Chemins et constantes
│   ├── data_loader.py                 Chargement, nettoyage, découpage
│   ├── feature_engineering.py         Variables et préprocesseur
│   ├── model_trainer.py               Pipelines, validation croisée, seuils, gains
│   ├── explainability.py              Contributions par variable d'origine
│   ├── predictor.py                   Inférence et explications d'un client
│   ├── campaign.py                    Simulation économique d'une campagne
│   └── customer_options.py            Modalités acceptées par variable
├── api/                               Service FastAPI (main, schémas, routes)
├── dashboards/streamlit_app.py        Application Streamlit
├── models/                            Modèle, fiche du modèle, scores de test
├── tests/                             Tests automatiques
├── .github/workflows/ci.yml           Intégration continue
├── Dockerfile, docker-compose.yml
└── requirements.txt, requirements-api.txt, requirements-dev.txt
```

## Utiliser le projet

### L'application

Le dashboard comporte trois onglets : évaluer un client (probabilité, décision, raisons principales), simuler une campagne (gain, ROI, rappel, précision, courbe du gain selon le seuil) et consulter la fiche du modèle. Les trois hypothèses économiques se règlent dans la barre latérale.

Le formulaire interdit les combinaisons impossibles : un client sans internet n'a pas d'options internet, un client sans téléphone n'a pas de lignes multiples.

### L'API

```bash
docker compose up --build
# Documentation interactive : http://localhost:8000/docs
```

Ou sans Docker :

```bash
pip install -r requirements-api.txt
uvicorn api.main:app --port 8000
```

Exemple d'appel (les 16 variables du modèle sont obligatoires) :

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure": 1, "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
    "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check"
  }'
```

Réponse :

```json
{
  "churn_probability": 0.6928,
  "threshold": 0.3333,
  "contact_recommended": true,
  "top_drivers": [
    {"feature": "tenure", "value": 1, "contribution": 1.0718, "effect": "increases_risk"},
    {"feature": "Contract", "value": "Month-to-month", "contribution": 0.4607, "effect": "increases_risk"},
    {"feature": "InternetService", "value": "Fiber optic", "contribution": 0.4416, "effect": "increases_risk"}
  ]
}
```

Choix de conception de l'API :
- **Validation stricte** : une modalité inconnue, un champ manquant ou en trop, une ancienneté négative ou une combinaison impossible renvoient une erreur 422.
- **Explications sans bibliothèque SHAP** : pour une régression logistique, la contribution d'une colonne vaut exactement coefficient x (valeur du client - moyenne de la base). Un test vérifie que la valeur de base et les contributions redonnent le score du modèle.
- **Seuil lu dans la fiche du modèle**, jamais écrit en dur.

Latence mesurée en local, sur 200 appels : médiane 22,5 ms, 95e percentile 38,0 ms, maximum 48,4 ms (sans réseau, sur une machine à deux cœurs).

### Reproduire les résultats

Les notebooks sont conçus pour Google Colab et se lisent dans l'ordre 01 à 07. Ils utilisent trois secrets Colab : `KAGGLE_USERNAME`, `KAGGLE_KEY` et `GITHUB_TOKEN`.

En local :

```bash
pip install -r requirements-dev.txt
kaggle datasets download -d blastchar/telco-customer-churn -p data/raw --unzip
python -m pytest -q tests
streamlit run dashboards/streamlit_app.py
```

Le fichier CSV d'origine n'est pas versionné : il se télécharge avec la commande ci-dessus (voir `data/README.md`).

## Tests et intégration continue

À chaque envoi sur GitHub, deux jobs s'exécutent :
1. **tests** : installation des dépendances figées et exécution de la suite pytest. Elle couvre les variables métier, les calculs de gain et de seuil, les contributions, l'API (réponses valides et rejets), la simulation de campagne, la correspondance entre les modalités du dashboard et celles de l'API, et l'exécution du dashboard.
2. **docker** : construction de l'image, démarrage du conteneur et interrogation de `/health`.

Les versions de Python 3.11 et 3.13 ont été vérifiées. Les versions des bibliothèques sont figées dans `requirements-api.txt` : un modèle scikit-learn n'est lisible qu'avec la version qui l'a produit (ici 1.6.1).

## Limites et hypothèses

- **Pas d'horizon temporel.** Les données sont un instantané : le modèle repère les clients à risque, il ne prédit pas un départ à une échéance donnée.
- **Gain et ROI conditionnels.** Ils dépendent de trois hypothèses non mesurées. Le taux de succès est supposé identique pour tous les clients, alors que certains clients partent quoi qu'on fasse.
- **Un seul jeu de test de 1 409 clients.** Les chiffres de gain portent une incertitude non quantifiée. Le PR-AUC du modèle final sur le test (0,630) est inférieur à celui de la même régression logistique avec 23 variables (0,654). L'écart (-0,024) est de l'ordre de l'écart-type de la validation croisée, qui, elle, ne voit aucune différence : la décision repose sur la validation croisée.
- **Associations, pas causes.** Les raisons affichées décrivent ce que le modèle a appris. Elles ne prouvent pas qu'agir sur une variable retiendra le client.
- **Variable sensible.** `SeniorCitizen` est conservée, avec une influence faible (rang 15 sur 16). Un usage réel demanderait une validation de conformité.
- **Contrats longs.** Les départs en cours de contrat sont presque absents des données : le faible taux de départ à deux ans ne prouve pas à lui seul une fidélité plus forte.
- **Service de démonstration.** L'API n'a ni authentification, ni limitation de débit, ni surveillance de la dérive du modèle.

## Pistes d'amélioration

- Modéliser l'ancienneté de façon non linéaire (splines) : son effet n'est pas linéaire, et la régression logistique actuelle le traite comme tel.
- Estimer l'incertitude des gains par rééchantillonnage.
- Passer à un modèle d'uplift pour cibler les clients qu'une action peut réellement retenir.
- Ajouter la surveillance de la dérive des données et des scores.

## Stack technique

Python 3.13 (3.11 vérifié en CI) · pandas · NumPy · scikit-learn 1.6.1 · XGBoost (comparaison) · SHAP (analyse) · FastAPI · Pydantic · uvicorn · Streamlit · Plotly · Docker · GitHub Actions · pytest

## Données

Telco Customer Churn, jeu de données d'exemple d'IBM diffusé sur Kaggle : https://www.kaggle.com/datasets/blastchar/telco-customer-churn. Le dépôt ne redistribue pas le fichier ; il contient seulement les probabilités calculées sur le jeu de test, sans aucune variable client.

## Auteur

**Anderson SIMO**
- GitHub : [@Andyjr29](https://github.com/Andyjr29)
- LinkedIn : [Anderson SIMO](https://www.linkedin.com/in/anderson-simo-987b7a227/)

## Licence

MIT
