"""Загрузка Wine, разделение и обучение. Этот же код используется в отчёте."""
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score

MODEL_NAMES = ("KNN", "Логистическая регрессия", "Дерево решений")
SEED = 42


def load_data():
    wine = load_wine(as_frame=True)
    return wine.data.copy(), wine.target.copy()


def split_data():
    X, y = load_data()
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


def make_models(selected, k=5, c=1.0, depth=3):
    if not selected or any(name not in MODEL_NAMES for name in selected):
        raise ValueError("Выберите хотя бы одну из трёх доступных моделей.")
    if not 1 <= k <= 25 or c <= 0 or not 1 <= depth <= 8:
        raise ValueError("Проверьте параметры моделей.")
    available = {
        "KNN": Pipeline([
            ("scale", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=k)),
        ]),
        "Логистическая регрессия": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=c, max_iter=2000)),
        ]),
        "Дерево решений": DecisionTreeClassifier(
            max_depth=depth, random_state=SEED
        ),
    }
    return {name: available[name] for name in selected}


def train_models(selected, k=5, c=1.0, depth=3):
    X_train, X_test, y_train, y_test = split_data()
    models = make_models(selected, k=k, c=c, depth=depth)
    rows, predictions = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        predictions[name] = predicted
        rows.append({
            "Модель": name,
            "Accuracy": accuracy_score(y_test, predicted),
            "F1-macro": f1_score(y_test, predicted, average="macro"),
            "Ошибки": int(np.sum(predicted != y_test.to_numpy())),
        })
    metrics = pd.DataFrame(rows).set_index("Модель")
    return {
        "metrics": metrics, "predictions": predictions, "models": models,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
    }
