from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from .pdf_report import generate_kidney_report_pdf

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "backend" / "model" / "kidneyguard_modelo_drc.joblib"

app = FastAPI(
    title="KidneyGuard API",
    description="Triagem simplificada de risco de Doença Renal Crônica (DRC) com orientações educativas.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "null",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modelo não encontrado em: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


model = load_model()

DEFAULT_FEATURE_VALUES: Dict[str, Any] = {
    "Age": 35.0,
    "BMI": 23.0,
    "AlcoholConsumption": 0.0,
    "PhysicalActivity": 5.0,
    "DietQuality": 7.0,
    "SleepQuality": 7.0,
    "SystolicBP": 120.0,
    "DiastolicBP": 80.0,
    "FastingBloodSugar": 90.0,
    "HbA1c": 5.3,
    "SerumCreatinine": 0.9,
    "BUNLevels": 14.0,
    "GFR": 95.0,
    "ProteinInUrine": 0.0,
    "ACR": 10.0,
    "Sodium": 140.0,
    "Potassium": 4.2,
    "Calcium": 9.5,
    "Phosphorus": 3.5,
    "HemoglobinLevels": 14.5,
    "CholesterolTotal": 180.0,
    "CholesterolLDL": 100.0,
    "CholesterolHDL": 55.0,
    "CholesterolTriglycerides": 120.0,
    "NSAIDsUse": 0.0,
    "FatigueLevels": 2.0,
    "NauseaVomiting": 0.0,
    "MuscleCramps": 0.0,
    "Itching": 0.0,
    "QualityOfLifeScore": 8.0,
    "MedicalCheckupsFrequency": 1.0,
    "MedicationAdherence": 1.0,
    "HealthLiteracy": 7.0,
    "Gender": 0,
    "Smoking": 0,
    "FamilyHistoryKidneyDisease": 0,
    "FamilyHistoryHypertension": 0,
    "FamilyHistoryDiabetes": 0,
    "PreviousAcuteKidneyInjury": 0,
    "UrinaryTractInfections": 0,
    "ACEInhibitors": 0,
    "Diuretics": 0,
    "Statins": 0,
    "AntidiabeticMedications": 0,
    "Edema": 0,
    "HeavyMetalsExposure": 0,
    "OccupationalExposureChemicals": 0,
    "WaterQuality": 1,
    "Ethnicity": 0,
}


class ScreeningQuestionnaire(BaseModel):
    model_config = ConfigDict(extra="allow")

    Age: float = Field(..., ge=0, le=120, description="Idade em anos")
    BMI: float | None = Field(
        default=None, ge=10, le=80, description="Índice de Massa Corporal")
    SystolicBP: float | None = Field(
        default=None, ge=60, le=260, description="Pressão sistólica (mmHg)")
    DiastolicBP: float | None = Field(
        default=None, ge=30, le=160, description="Pressão diastólica (mmHg)")
    FastingBloodSugar: float | None = Field(
        default=None, ge=30, le=600, description="Glicemia de jejum")
    HbA1c: float | None = Field(
        default=None, ge=3, le=20, description="Hemoglobina glicada (%)")
    Smoking: int | None = Field(
        default=0, ge=0, le=1, description="Tabagismo (0 = não, 1 = sim)")
    FamilyHistoryKidneyDisease: int | None = Field(
        default=0, ge=0, le=1, description="Histórico familiar de DRC")
    FamilyHistoryHypertension: int | None = Field(
        default=0, ge=0, le=1, description="Histórico familiar de hipertensão")
    FamilyHistoryDiabetes: int | None = Field(
        default=0, ge=0, le=1, description="Histórico familiar de diabetes")
    Edema: int | None = Field(default=0, ge=0, le=1,
                              description="Inchaço / edema (0 = não, 1 = sim)")
    FatigueLevels: float | None = Field(
        default=None, ge=0, le=10, description="Nível de fadiga")
    NSAIDsUse: float | None = Field(
        default=None, ge=0, le=10, description="Uso de anti-inflamatórios (AINEs)")


class ScreeningResponse(BaseModel):
    risco_detectado: bool
    nivel_risco: str
    probabilidade_risco: float | None = None
    score_fatores_risco: int
    predicao_bruta: Any
    orientacoes: list[str]
    aviso_medico: str


def _prepare_features(payload: ScreeningQuestionnaire) -> pd.DataFrame:
    raw_data: Dict[str, Any] = {
        k: v for k, v in payload.model_dump().items() if not (k == "additionalProp1" and v == {})
    }

    expected_cols = (
        list(model.feature_names_in_)
        if hasattr(model, "feature_names_in_")
        else list({**DEFAULT_FEATURE_VALUES, **raw_data}.keys())
    )

    row: Dict[str, Any] = {}
    for col in expected_cols:
        val = raw_data.get(col, None)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            val = DEFAULT_FEATURE_VALUES.get(col, 0.0)
        row[col] = val

    df = pd.DataFrame([row], columns=expected_cols)

    for col in df.columns:
        if df[col].dtype == object:
            converted = pd.to_numeric(df[col], errors="coerce")
            if not converted.isna().all():
                default_num = DEFAULT_FEATURE_VALUES.get(col, 0.0)
                df[col] = converted.fillna(default_num if isinstance(
                    default_num, (int, float)) else 0.0)
            else:
                default_cat = DEFAULT_FEATURE_VALUES.get(col, "unknown")
                df[col] = df[col].fillna(str(default_cat)).astype(str)
        elif pd.api.types.is_numeric_dtype(df[col]):
            default_num = DEFAULT_FEATURE_VALUES.get(col, 0.0)
            df[col] = (
                df[col]
                .replace([np.inf, -np.inf], np.nan)
                .fillna(default_num if isinstance(default_num, (int, float)) else 0.0)
            )

    return df


def _calculate_clinical_score(data: Dict[str, Any]) -> int:
    """Calcula um score complementar de fatores clínicos informados no formulário."""
    score = 0
    if (data.get("Age") or 0) >= 60:
        score += 1
    if (data.get("SystolicBP") or 0) >= 140 or (data.get("DiastolicBP") or 0) >= 90:
        score += 2
    if (data.get("FastingBloodSugar") or 0) >= 126 or (data.get("HbA1c") or 0) >= 6.5:
        score += 2
    if data.get("Smoking") == 1:
        score += 1
    if data.get("FamilyHistoryKidneyDisease") == 1:
        score += 2
    if data.get("FamilyHistoryHypertension") == 1 or data.get("FamilyHistoryDiabetes") == 1:
        score += 1
    if data.get("Edema") == 1:
        score += 2
    if (data.get("NSAIDsUse") or 0) >= 3:
        score += 1
    return score


def _interpret_model_prediction(
    pred_label: int,
    prob_risco: float | None,
    score_risco: int,
) -> tuple[bool, str]:
    high_prob = prob_risco is not None and prob_risco >= 0.98
    mod_prob = prob_risco is not None and prob_risco >= 0.96

    if score_risco >= 4 or (high_prob and score_risco >= 2):
        return True, "Risco Elevado / Atenção"

    if score_risco >= 2 or (mod_prob and score_risco >= 1):
        return False, "Risco Moderado / Acompanhamento"

    if prob_risco is None and pred_label == 1 and score_risco >= 2:
        return True, "Risco Elevado / Atenção"

    return False, "Risco Baixo / Preventivo"


def _build_guidance(risco_detectado: bool, nivel_risco: str, data: Dict[str, Any]) -> list[str]:
    orientacoes: list[str] = []

    if risco_detectado:
        orientacoes.append(
            f"Classificação do modelo ({nivel_risco}): os dados inseridos apontam sinal de atenção à saúde renal. Procure um médico ou clínico geral para avaliação."
        )
        orientacoes.append(
            "Converse com um profissional de saúde sobre exames básicos de acompanhamento, como creatinina sérica, taxa de filtração glomerular (TFG/GFR) e exame de urina."
        )
    elif "Moderado" in nivel_risco:
        orientacoes.append(
            f"Classificação do modelo ({nivel_risco}): a probabilidade estimada ficou em faixa intermediária. Vale acompanhar e conversar com um profissional de saúde."
        )
        orientacoes.append(
            "Mantenha hábitos saudáveis e realize check-ups periódicos com avaliação de pressão, glicemia e exames renais básicos."
        )
    else:
        orientacoes.append(
            f"Classificação do modelo ({nivel_risco}): não foi indicado risco elevado nesta triagem, mas manter bons hábitos continua essencial para proteger os rins."
        )
        orientacoes.append(
            "Realize check-ups periódicos e monitore sua saúde conforme orientação médica."
        )

    if (data.get("SystolicBP") or 0) >= 140 or (data.get("DiastolicBP") or 0) >= 90:
        orientacoes.append(
            "Acompanhe sua pressão arterial com frequência e reduza o excesso de sódio na alimentação.")

    if (data.get("FastingBloodSugar") or 0) >= 126 or (data.get("HbA1c") or 0) >= 6.5:
        orientacoes.append(
            "Mantenha o controle glicêmico monitorado, pois alterações no açúcar do sangue impactam os rins ao longo do tempo.")

    if (data.get("NSAIDsUse") or 0) > 0:
        orientacoes.append(
            "Evite a automedicação com anti-inflamatórios (AINEs) sem orientação médica.")

    if data.get("Smoking") == 1:
        orientacoes.append(
            "Reduzir ou cessar o tabagismo traz benefícios diretos para a circulação e a proteção renal.")

    return orientacoes


@app.get("/")
def health_check():
    return {"status": "ok", "servico": "KidneyGuard API"}


@app.post("/avaliar", response_model=ScreeningResponse)
def avaliar_risco(questionario: ScreeningQuestionnaire):
    try:
        features_df = _prepare_features(questionario)
        pred = model.predict(features_df)[0]
        pred_int = int(pred.item() if hasattr(pred, "item") else pred)

        prob_risco: float | None = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(features_df)[0]
            classes = list(model.classes_)
            idx_pos = classes.index(1) if 1 in classes else len(probs) - 1
            prob_risco = float(probs[idx_pos])
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Erro ao processar triagem: {exc}") from exc

    data_dict = questionario.model_dump()
    score_risco = _calculate_clinical_score(data_dict)
    risco_detectado, nivel_risco = _interpret_model_prediction(
        pred_int, prob_risco, score_risco)
    orientacoes = _build_guidance(risco_detectado, nivel_risco, data_dict)

    return ScreeningResponse(
        risco_detectado=risco_detectado,
        nivel_risco=nivel_risco,
        probabilidade_risco=round(
            prob_risco, 4) if prob_risco is not None else None,
        score_fatores_risco=score_risco,
        predicao_bruta=pred_int,
        orientacoes=orientacoes,
        aviso_medico="Esta ferramenta tem caráter informativo e de triagem inicial; não substitui diagnóstico médico.",
    )


class PdfReportRequest(BaseModel):
    questionario: Dict[str, Any]
    resultado: ScreeningResponse


@app.post("/relatorio-pdf")
def gerar_relatorio_pdf(payload: PdfReportRequest):
    try:
        pdf_bytes = generate_kidney_report_pdf(
            questionario=payload.questionario,
            resultado=payload.resultado.model_dump(),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Erro ao gerar relatório PDF: {exc}") from exc

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": 'attachment; filename="relatorio-kidneyguard.pdf"',
            "Cache-Control": "no-store",
        },
    )
