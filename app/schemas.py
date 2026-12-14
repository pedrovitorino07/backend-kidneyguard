from pydantic import BaseModel, Field
from typing import Optional


class QuestionarioInput(BaseModel):
    Age: int = Field(..., ge=1, le=120, description="Idade em anos")
    Gender: int = Field(..., ge=0, le=1,
                        description="0 = Feminino, 1 = Masculino")
    Ethnicity: str = Field(default="Caucasian", description="Etnia")
    BMI: Optional[float] = Field(None, description="IMC (opcional)")
    Smoking: int = Field(..., ge=0, le=1,
                         description="Fumante? 0 = Não, 1 = Sim")
    AlcoholConsumption: Optional[float] = Field(
        0.0, description="Consumo semanal de álcool")
    PhysicalActivity: Optional[float] = Field(
        3.0, description="Horas de atividade física/semana")

    FamilyHistoryKidneyDisease: int = Field(..., ge=0, le=1)
    FamilyHistoryHypertension: int = Field(..., ge=0, le=1)
    FamilyHistoryDiabetes: int = Field(..., ge=0, le=1)
    PreviousAcuteKidneyInjury: int = Field(..., ge=0, le=1)
    UrinaryTractInfections: int = Field(..., ge=0, le=1)

    Edema: int = Field(..., ge=0, le=1, description="Inchaço nas pernas/pés")
    FatigueLevels: float = Field(..., ge=0, le=10,
                                 description="Nível de fadiga (0 a 10)")
    NauseaVomiting: float = Field(0.0, ge=0, le=10)
    MuscleCramps: float = Field(0.0, ge=0, le=10)
    Itching: float = Field(0.0, ge=0, le=10)

    SystolicBP: Optional[float] = None
    DiastolicBP: Optional[float] = None
    FastingBloodSugar: Optional[float] = None
    HbA1c: Optional[float] = None
    SerumCreatinine: Optional[float] = None
    GFR: Optional[float] = None
    ProteinInUrine: Optional[float] = None


class DiagnosticoOutput(BaseModel):
    risco: str
    probabilidade: Optional[float] = None
    mensagem: str
