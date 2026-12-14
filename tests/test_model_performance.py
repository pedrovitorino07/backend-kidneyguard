from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "backend" / "model" / "kidneyguard_modelo_drc.joblib"
TEST_DATA_PATH = BASE_DIR / "backend" / "data" / "kidneyguard_test_dataset.csv"

TARGET_COL = "Diagnosis"
DROP_COLS = ["PatientID", "DoctorInCharge", TARGET_COL]

F1_MACRO_MIN = 0.60
BALANCED_ACCURACY_MIN = 0.63
RECALL_CLASS_0_MIN = 0.40


def _load_model_and_test_data():
    model = joblib.load(MODEL_PATH)
    df_test = pd.read_csv(TEST_DATA_PATH)

    if TARGET_COL not in df_test.columns:
        raise ValueError(f"Coluna alvo '{TARGET_COL}' não encontrada em {TEST_DATA_PATH}.")

    X_test = df_test.drop(columns=DROP_COLS, errors="ignore")
    y_test = df_test[TARGET_COL].astype(int)
    return model, X_test, y_test


def test_model_prediction_format():
    model, X_test, _ = _load_model_and_test_data()

    preds = model.predict(X_test)
    assert len(preds) == len(X_test)
    assert not pd.isna(preds).any()
    assert set(np.unique(preds)).issubset({0, 1})

    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(X_test)
        assert probas.shape == (len(X_test), 2)
        assert not np.isnan(probas).any()
        assert np.allclose(probas.sum(axis=1), 1.0, atol=1e-5)


def test_model_performance_thresholds():
    model, X_test, y_test = _load_model_and_test_data()
    y_pred = model.predict(X_test)

    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    recall_class_0 = recall_score(y_test, y_pred, pos_label=0, average="binary", zero_division=0)

    print(
        f"\nMétricas (Teste) -> F1 Macro: {f1_macro:.4f} (min {F1_MACRO_MIN:.2f}) | "
        f"Balanced Accuracy: {bal_acc:.4f} (min {BALANCED_ACCURACY_MIN:.2f}) | "
        f"Recall Classe 0: {recall_class_0:.4f} (min {RECALL_CLASS_0_MIN:.2f})"
    )

    assert f1_macro >= F1_MACRO_MIN
    assert bal_acc >= BALANCED_ACCURACY_MIN
    assert recall_class_0 >= RECALL_CLASS_0_MIN
