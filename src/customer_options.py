"""Modalités acceptées pour chaque variable : source unique pour le dashboard.
Un test vérifie qu'elles sont identiques à celles du schéma de l'API."""

YES_NO = ["Yes", "No"]

OPTIONS = {
    "SeniorCitizen": [0, 1],
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": YES_NO,
    "PaymentMethod": [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    ],
}

INTERNET_DEPENDENT = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]

LABELS = {
    "tenure": "Ancienneté (mois)",
    "SeniorCitizen": "Client senior",
    "Partner": "Vit en couple",
    "Dependents": "Personnes à charge",
    "PhoneService": "Service téléphone",
    "MultipleLines": "Plusieurs lignes",
    "InternetService": "Service internet",
    "OnlineSecurity": "Sécurité en ligne",
    "OnlineBackup": "Sauvegarde en ligne",
    "DeviceProtection": "Protection des appareils",
    "TechSupport": "Support technique",
    "StreamingTV": "TV en streaming",
    "StreamingMovies": "Films en streaming",
    "Contract": "Contrat",
    "PaperlessBilling": "Facturation sans papier",
    "PaymentMethod": "Moyen de paiement",
}
