from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "backend" / "data" / "kidneyguard_test_dataset.csv"
MODEL_OUT = BASE_DIR / "backend" / "model" / "kidneyguard_modelo_drc.joblib"
TARGET_COL = "Diagnosis"

df = pd.read_csv(DATA_PATH)

cols_to_drop = [
    c for c in [TARGET_COL, "PatientID", "DoctorInCharge", "Unnamed: 0"] if c in df.columns
]
X = df.drop(columns=cols_to_drop)
y = df[TARGET_COL]

candidate_num_cols = [
    "Age", "BMI", "AlcoholConsumption", "PhysicalActivity", "DietQuality",
    "SleepQuality", "SystolicBP", "DiastolicBP", "FastingBloodSugar", "HbA1c",
    "SerumCreatinine", "BUNLevels", "GFR", "ProteinInUrine", "ACR", "Sodium",
    "Potassium", "Calcium", "Phosphorus", "HemoglobinLevels", "CholesterolTotal",
    "CholesterolLDL", "CholesterolHDL", "CholesterolTriglycerides", "NSAIDsUse",
    "FatigueLevels", "NauseaVomiting", "MuscleCramps", "Itching",
    "QualityOfLifeScore", "MedicalCheckupsFrequency", "MedicationAdherence",
    "HealthLiteracy",
]

candidate_bin_cols = [
    "Gender", "Smoking", "FamilyHistoryKidneyDisease",
    "FamilyHistoryHypertension", "FamilyHistoryDiabetes",
    "PreviousAcuteKidneyInjury", "UrinaryTractInfections", "ACEInhibitors",
    "Diuretics", "Statins", "AntidiabeticMedications", "Edema",
    "HeavyMetalsExposure", "OccupationalExposureChemicals", "WaterQuality",
]

candidate_nom_cols = ["Ethnicity"]

num_cols = [c for c in candidate_num_cols if c in X.columns]
bin_cols = [c for c in candidate_bin_cols if c in X.columns]
nom_cols = [c for c in candidate_nom_cols if c in X.columns]

known_cols = set(num_cols + bin_cols + nom_cols)
extra_cols = [c for c in X.columns if c not in known_cols]
for col in extra_cols:
    if pd.api.types.is_numeric_dtype(X[col]):
        num_cols.append(col)
    else:
        nom_cols.append(col)

transformers = []
if num_cols:
    transformers.append((
        "num",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]),
        num_cols,
    ))
if bin_cols:
    transformers.append((
        "bin",
        SimpleImputer(strategy="most_frequent"),
        bin_cols,
    ))
if nom_cols:
    transformers.append((
        "nom",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]),
        nom_cols,
    ))

prep = ColumnTransformer(
    transformers=transformers,
    remainder="drop",
)

pipeline = Pipeline([
    ("prep", prep),
    ("clf", SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42)),
])

X_train, _, y_train, _ = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipeline.fit(X_train, y_train)

MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(pipeline, MODEL_OUT)
print(f"Modelo salvo com sucesso em: {MODEL_OUT}")
