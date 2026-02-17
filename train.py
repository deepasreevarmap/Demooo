import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

print("Loading data...")

data = pd.read_csv("data/churn.csv")

X = data.drop("churn", axis=1)
y = data["churn"]

print("Splitting data...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Starting MLflow run...")

with mlflow.start_run():

    model = LogisticRegression(max_iter=300)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("Accuracy:", accuracy)

    mlflow.log_param("model", "LogisticRegression")
    mlflow.log_metric("accuracy", accuracy)

    joblib.dump(model, "model.pkl")

    mlflow.log_artifact("model.pkl")

print("Training complete")
