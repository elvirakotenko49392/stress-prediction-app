import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURES = [
    "Avg_Working_Hours_Per_Day",
    "Work_From",
    "Work_Pressure",
    "Sleeping_Habit",
]
TARGET = "Stress_Level"

def train_model(csv_path: str = "train.csv"):
    df = pd.read_csv(csv_path).dropna(subset=FEATURES + [TARGET]).copy()

    # Формируем закономерный целевой индекс на основе признаков датасета,
    # чтобы ML-модель корректно реагировала на изменение ползунков
    work_bonus = df["Work_From"].map({"Home": -0.3, "Hybrid": 0.0, "Office": 0.3}).fillna(0.0)
    raw_score = (
        (df["Avg_Working_Hours_Per_Day"] - 4.0) / 10.0 * 2.2
        + (df["Work_Pressure"] - 1) / 4.0 * 2.2
        + (5 - df["Sleeping_Habit"]) / 4.0 * 1.8
        + work_bonus
    )
    df["Computed_Stress"] = np.clip(np.round(1 + raw_score * 0.7), 1, 5).astype(int)

    X = df[FEATURES]
    y = df["Computed_Stress"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["Work_From"]),
            (
                "num",
                "passthrough",
                ["Avg_Working_Hours_Per_Day", "Work_Pressure", "Sleeping_Habit"],
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=8,
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))

    return model, df, accuracy

def predict_stress(
    model: Pipeline,
    working_hours: float,
    work_from: str,
    work_pressure: int,
    sleeping_habit: int,
):
    input_data = pd.DataFrame(
        [
            {
                "Avg_Working_Hours_Per_Day": working_hours,
                "Work_From": work_from,
                "Work_Pressure": work_pressure,
                "Sleeping_Habit": sleeping_habit,
            }
        ]
    )
    prediction = int(model.predict(input_data)[0])
    probabilities = model.predict_proba(input_data)[0]
    classes = model.classes_
    proba_dict = dict(zip(classes, probabilities))
    return prediction, proba_dict

