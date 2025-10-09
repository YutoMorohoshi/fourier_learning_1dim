from pydantic import BaseModel, Field


from .get_1dim_hamil import get_1dim_hamil
from .get_2dim_hamil import get_2dim_hamil


class HeisenbergModel(BaseModel):
    n_qubits: int = Field(default=12, description="The number of qubits")
    Js: list[float] = Field(default=[], description="The couplings")
    dim: int = Field(default=1, description="The dimension of the system")

    @property
    def hamil(self):
        if self.dim == 1:
            return get_1dim_hamil(self.n_qubits, self.Js)
        elif self.dim == 2:
            return get_2dim_hamil(self.n_qubits, self.Js)
        else:
            raise ValueError(f"Dimension {self.dim} is not supported")
