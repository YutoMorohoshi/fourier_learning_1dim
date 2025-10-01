from pydantic import BaseModel, Field


class CircuitParameters(BaseModel):
    C: int = Field(default=3, description="The number of Trotter steps")
    n_samples: int = Field(default=55, description="The number of samples")
    n_shots: int = Field(default=1000, description="The number of shots")
    n_features: int = Field(default=12, description="The number of features")
    backend: str = Field(default="ibm_kobe", description="The backend")
