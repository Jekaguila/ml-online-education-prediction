# Machine Learning Model Training

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

# Load data
data = pd.read_csv("../data/processed/student_processed.csv")

X = data.drop("dropout", axis=1)
y = data["dropout"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100)

model.fit(X_train, y_train)

# Predictions
pred = model.predict(X_test)

print(classification_report(y_test, pred))

# Save model
joblib.dump(model, "../models/dropout_model.pkl")
