# Model Explainability using SHAP

import pandas as pd
import shap
import joblib

data = pd.read_csv("../data/processed/student_processed.csv")

model = joblib.load("../models/dropout_model.pkl")

X = data.drop("dropout", axis=1)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

shap.summary_plot(shap_values, X)
