from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score, recall_score

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "backend" / "model" / "kidneyguard_modelo_drc.joblib"
TEST_DATA_PATH = BASE_DIR / "backend" / "data" / "kidneyguard_test_dataset.csv"

TARGET_COLUMN = "Diagnosis"

MIN_ACCURACY = 0.80
MIN_RECALL = 0.82
MIN_F1_SCORE = 0.80


@pytest.fixture(scope="module")
def model():
    assert MODEL_PATH.exists(), f"Modelo não encontrado em: {MODEL_PATH}"
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def test_data():
    assert TEST_DATA_PATH.exists(
    ), f"Dataset de teste não encontrado em: {TEST_DATA_PATH}"
    df = pd.read_csv(TEST_DATA_PATH)
    assert TARGET_COLUMN in df.columns, (
        f"Coluna alvo '{TARGET_COLUMN}' não encontrada. Colunas disponíveis: {list(df.columns)}"
    )

    cols_to_drop = [c for c in [TARGET_COLUMN, "PatientID",
                                "DoctorInCharge", "Unnamed: 0"] if c in df.columns]
    X_test = df.drop(columns=cols_to_drop)
    y_test = df[TARGET_COLUMN]
    return X_test, y_test


def test_model_prediction_format(model, test_data):
    X_test, _ = test_data
    preds = model.predict(X_test)

    assert len(preds) == len(
        X_test), "Quantidade de previsões difere do número de amostras."
    assert not pd.isna(preds).any(), "Existem valores nulos/NaN nas previsões."


def test_model_performance_thresholds(model, test_data):
    X_test, y_test = test_data
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print(
        f"\nMétricas -> Accuracy: {accuracy:.4f} | Recall: {recall:.4f} | F1-Score: {f1:.4f}")

    assert accuracy >= MIN_ACCURACY, f"Accuracy ({accuracy:.4f}) abaixo do mínimo ({MIN_ACCURACY})"
    assert recall >= MIN_RECALL, f"Recall ({recall:.4f}) abaixo do mínimo ({MIN_RECALL})"
    assert f1 >= MIN_F1_SCORE, f"F1-Score ({f1:.4f}) abaixo do mínimo ({MIN_F1_SCORE})"
