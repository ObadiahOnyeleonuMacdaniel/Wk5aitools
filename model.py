model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.03,
    max_depth=3,
    subsample=0.8,
    colsample_bytree=0.8,
    lambda_=1.0,
    alpha=0.5,
    random_state=42
)
