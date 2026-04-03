import pandas as pd
import joblib
import mlflow
import mlflow.xgboost
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# Load dataset
data = pd.read_csv("fraud_insurance_claims.csv")

# Example preprocessing (adjust to your dataset)
X = data.drop("fraud_reported", axis=1)
y = data["fraud_reported"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Start MLflow experiment
mlflow.set_experiment("Fraud_Model_Training")

with mlflow.start_run(run_name="XGB_Fraud_Model"):
    # Define model
    model = XGBClassifier(
        learning_rate=0.1,
        max_depth=6,
        n_estimators=100,
        random_state=42
    )

    # Log parameters
    mlflow.log_param("learning_rate", 0.1)
    mlflow.log_param("max_depth", 6)
    mlflow.log_param("n_estimators", 100)

    # Train
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    # Log metrics
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_score", f1)

    # Save model
    joblib.dump(model, "fraud_xgb_model.pkl")
    joblib.dump(X_train.columns, "model_columns.pkl")

    # Log model to MLflow
    mlflow.xgboost.log_model(model, "fraud_model")