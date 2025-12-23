import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import mlflow
mlflow.set_tracking_uri("http://127.0.0.1:5000/")
mlflow.set_experiment("Student-Performance")
import mlflow.sklearn

# Load dataset hasil preprocessing
df = pd.read_csv(
    "preprocessing/student-performance_preprocessing/data.csv"
)

X = df.drop(columns=["Performance_Level"])
y = df["Performance_Level"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Aktifkan autolog
mlflow.sklearn.autolog()

with mlflow.start_run(run_name="LogReg"):
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("Accuracy:", acc)
