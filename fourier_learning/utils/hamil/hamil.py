from pydantic import BaseModel, Field


from .get_1dim_hamil import get_1dim_hamil


class HeisenbergModel(BaseModel):
    n_qubits: int = Field(default=12, description="The number of qubits")
    Js: list[float] = Field(default=[], description="The couplings")

    @property
    def hamil(self):
        return get_1dim_hamil(self.n_qubits, self.Js)
