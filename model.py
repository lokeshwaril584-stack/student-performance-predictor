from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "student_data.csv"

NUMERIC_FEATURES = [
    "study_hours",
    "attendance",
    "previous_score",
    "assignments_completed",
    "sleep_hours",
]
CATEGORICAL_FEATURES = ["extracurricular", "parent_education", "internet_access"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def train_model():
    data = pd.read_csv(DATA_FILE)
    x = data[FEATURES]
    y = data["final_score"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=250, random_state=42, min_samples_leaf=1)),
        ]
    )

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    metrics = {
        "mae": round(float(mean_absolute_error(y_test, predictions)), 2),
        "r2": round(float(r2_score(y_test, predictions)), 2),
        "students": int(len(data)),
    }
    pipeline.fit(x, y)
    return pipeline, metrics


def predict_student(pipeline, student):
    values = {key: [value] for key, value in student.items()}
    prediction = float(pipeline.predict(pd.DataFrame(values))[0])
    return round(max(0, min(100, prediction)), 1)


def performance_band(score):
    if score >= 85:
        return "Excellent", "Your current learning pattern is strongly associated with high performance."
    if score >= 70:
        return "Good", "You are on a positive track. Small, consistent improvements can lift your result."
    if score >= 50:
        return "Developing", "There is a solid base to build on with more focused study and practice."
    return "Needs focus", "A structured routine and extra academic support could make a meaningful difference."
