"""Esquema de entrada validado: 34 variables del estudiante (rangos del dataset original)."""
from typing import Optional
from pydantic import BaseModel, Field, model_validator

# (nombre_api, columna_dataset, mínimo, máximo)
SPEC = [
    ("marital_status", "Marital status", 1, 6), ("application_mode", "Application mode", 1, 60),
    ("application_order", "Application order", 0, 9), ("course", "Course", 1, 10000),
    ("daytime_evening", "Daytime/evening attendance", 0, 1), ("previous_qualification", "Previous qualification", 1, 60),
    ("nationality", "Nacionality", 1, 150), ("mothers_qualification", "Mother's qualification", 1, 60),
    ("fathers_qualification", "Father's qualification", 1, 60), ("mothers_occupation", "Mother's occupation", 0, 300),
    ("fathers_occupation", "Father's occupation", 0, 300), ("displaced", "Displaced", 0, 1),
    ("special_needs", "Educational special needs", 0, 1), ("debtor", "Debtor", 0, 1),
    ("tuition_up_to_date", "Tuition fees up to date", 0, 1), ("gender", "Gender", 0, 1),
    ("scholarship", "Scholarship holder", 0, 1), ("age_at_enrollment", "Age at enrollment", 16, 100),
    ("international", "International", 0, 1),
    ("cu1_credited", "Curricular units 1st sem (credited)", 0, 40), ("cu1_enrolled", "Curricular units 1st sem (enrolled)", 0, 40),
    ("cu1_evaluations", "Curricular units 1st sem (evaluations)", 0, 80), ("cu1_approved", "Curricular units 1st sem (approved)", 0, 40),
    ("cu1_grade", "Curricular units 1st sem (grade)", 0, 20), ("cu1_without_eval", "Curricular units 1st sem (without evaluations)", 0, 40),
    ("cu2_credited", "Curricular units 2nd sem (credited)", 0, 40), ("cu2_enrolled", "Curricular units 2nd sem (enrolled)", 0, 40),
    ("cu2_evaluations", "Curricular units 2nd sem (evaluations)", 0, 80), ("cu2_approved", "Curricular units 2nd sem (approved)", 0, 40),
    ("cu2_grade", "Curricular units 2nd sem (grade)", 0, 20), ("cu2_without_eval", "Curricular units 2nd sem (without evaluations)", 0, 40),
    ("unemployment_rate", "Unemployment rate", 0, 30), ("inflation_rate", "Inflation rate", -5, 15), ("gdp", "GDP", -15, 15),
]
API2COL = {a: c for a, c, _, _ in SPEC}
COL2API = {c: a for a, c, _, _ in SPEC}
RANGES = {c: (lo, hi) for _, c, lo, hi in SPEC}


class Student(BaseModel):
    """Datos de un estudiante. No incluye identificadores personales."""
    marital_status: int = Field(..., ge=1, le=6)
    application_mode: int = Field(..., ge=1, le=60)
    application_order: int = Field(..., ge=0, le=9)
    course: int = Field(..., ge=1, le=10000)
    daytime_evening: int = Field(..., ge=0, le=1)
    previous_qualification: int = Field(..., ge=1, le=60)
    nationality: int = Field(..., ge=1, le=150)
    mothers_qualification: int = Field(..., ge=1, le=60)
    fathers_qualification: int = Field(..., ge=1, le=60)
    mothers_occupation: int = Field(..., ge=0, le=300)
    fathers_occupation: int = Field(..., ge=0, le=300)
    displaced: int = Field(..., ge=0, le=1)
    special_needs: int = Field(..., ge=0, le=1)
    debtor: int = Field(..., ge=0, le=1)
    tuition_up_to_date: int = Field(..., ge=0, le=1)
    gender: int = Field(..., ge=0, le=1)
    scholarship: int = Field(..., ge=0, le=1)
    age_at_enrollment: int = Field(..., ge=16, le=100)
    international: int = Field(..., ge=0, le=1)
    cu1_credited: int = Field(..., ge=0, le=40)
    cu1_enrolled: int = Field(..., ge=0, le=40)
    cu1_evaluations: int = Field(..., ge=0, le=80)
    cu1_approved: int = Field(..., ge=0, le=40)
    cu1_grade: float = Field(..., ge=0, le=20)
    cu1_without_eval: int = Field(..., ge=0, le=40)
    cu2_credited: int = Field(..., ge=0, le=40)
    cu2_enrolled: int = Field(..., ge=0, le=40)
    cu2_evaluations: int = Field(..., ge=0, le=80)
    cu2_approved: int = Field(..., ge=0, le=40)
    cu2_grade: float = Field(..., ge=0, le=20)
    cu2_without_eval: int = Field(..., ge=0, le=40)
    unemployment_rate: float = Field(..., ge=0, le=30)
    inflation_rate: float = Field(..., ge=-5, le=15)
    gdp: float = Field(..., ge=-15, le=15)

    @model_validator(mode="after")
    def coherence(self):
        if self.cu1_approved > self.cu1_enrolled or self.cu2_approved > self.cu2_enrolled:
            raise ValueError("Las unidades aprobadas no pueden superar las unidades inscritas del semestre.")
        return self

    def to_row(self) -> dict:
        return {col: getattr(self, api) for api, col in API2COL.items()}


class Contribution(BaseModel):
    variable: str
    valor: Optional[float]
    contribucion_abandono: float


class Prediction(BaseModel):
    clase: str
    probabilidades: dict
    riesgo_abandono: float
    nivel_atencion: str
    explicacion: Optional[list[Contribution]] = None
    latencia_ms: float
