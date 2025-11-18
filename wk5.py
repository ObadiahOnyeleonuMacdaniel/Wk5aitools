import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from xgboost import XGBClassifier

# -----------------------------------------
# 1. Create Synthetic Medical Dataset
# -----------------------------------------
np.random.seed(42)

n = 500

data = pd.DataFrame({
    "age": np.random.randint(20, 90, n),
    "gender": np.random.choice(["Male", "Female"], n),
    "length_of_stay": np.random.randint(1, 15, n),
    "prior_admissions": np.random.randint(0, 5, n),
    "avg_heart_rate": np.random.normal(80, 10, n),
    "discharge_type": np.random.choice(["Home", "Rehab", "Nursing Facility"], n),
    "lab_abnormalities": np.random.randint(0, 4, n),
    "readmitted_30d": np.random.choice([0, 1], n, p=[0.7, 0.3])
})

X = data.drop("readmitted_30d", axis=1)
y = data["readmitted_30d"]

# -----------------------------------------
# 2. Preprocessing Pipeline
# -----------------------------------------

categorical = ["gender", "discharge_type"]
numerical = ["age", "length_of_stay", "prior_admissions", "avg_heart_rate", "lab_abnormalities"]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numerical),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
])

# -----------------------------------------
# 3. Define Model
# -----------------------------------------

model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

# Full pipeline
pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", model)
])

# -----------------------------------------
# 4. Train/Test Split
# -----------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# -----------------------------------------
# 5. Fit Model
# -----------------------------------------
pipeline.fit(X_train, y_train)

# -----------------------------------------
# 6. Predictions & Metrics
# -----------------------------------------
y_pred = pipeline.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

cm, precision, recall
