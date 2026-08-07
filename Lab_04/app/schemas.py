from pydantic import BaseModel, Field


class RegressionRequest(BaseModel):
    age: float
    sex: float
    bmi: float
    bp: float
    s1: float
    s2: float
    s3: float
    s4: float
    s5: float
    s6: float


class RegressionResponse(BaseModel):
    prediction: float = Field(..., description="Predicted diabetes progression score")


class ClassificationRequest(BaseModel):
    Pclass: int = Field(..., ge=1, le=3, description="Passenger class (1, 2, or 3)")
    Sex: str = Field(..., description="'male' or 'female'")
    Age: float = Field(..., ge=0, le=120)
    SibSp: int = Field(..., ge=0, description="# of siblings/spouses aboard")
    Parch: int = Field(..., ge=0, description="# of parents/children aboard")
    Fare: float = Field(..., ge=0)
    Embarked: str = Field(..., description="'S', 'C', or 'Q'")


class ClassificationResponse(BaseModel):
    survived: bool
    survival_probability: float = Field(..., ge=0, le=1)


class HealthResponse(BaseModel):
    status: str
    regression_model_loaded: bool
    classification_model_loaded: bool
