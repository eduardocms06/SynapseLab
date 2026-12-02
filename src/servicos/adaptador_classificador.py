from typing import Any

from src.dominio.modelo_base import IModelo
from src.excecoes import (
    DadoInvalidoError,
    DimensoesIncompativeisError,
    ModeloNaoTreinadoError
)


class AdaptadorClassificador(IModelo):
    """
    Adapta modelos externos à interface do SynapseLab.
    """

    def __init__(self, modelo_externo: Any):
        self._modelo_externo = modelo_externo
        self._treinado = False

        if (
            callable(getattr(modelo_externo, "ajustar", None))
            and callable(getattr(modelo_externo, "classificar", None))
        ):
            self._metodo_treinar = modelo_externo.ajustar
            self._metodo_prever = modelo_externo.classificar

        elif (
            callable(getattr(modelo_externo, "fit", None))
            and callable(getattr(modelo_externo, "predict", None))
        ):
            self._metodo_treinar = modelo_externo.fit
            self._metodo_prever = modelo_externo.predict

        else:
            raise DadoInvalidoError(
                "Modelo externo não possui métodos compatíveis."
            )

    def treinar(self, X: list[list[float]], y: list) -> None:

        if not X or not y:
            raise DadoInvalidoError(
                "Os dados de treinamento não podem estar vazios."
            )

        if len(X) != len(y):
            raise DimensoesIncompativeisError(
                "A quantidade de amostras e rótulos deve ser igual."
            )

        self._metodo_treinar(X, y)
        self._treinado = True

    def prever(self, x: list[list[float]]) -> list:

        if not self._treinado:
            raise ModeloNaoTreinadoError(
                "O modelo ainda não foi treinado."
            )

        if not x:
            raise DadoInvalidoError(
                "Os dados de previsão não podem estar vazios."
            )

        return self._metodo_prever(x)

    def nome_modelo(self) -> str:
        return f"Adaptador de {type(self._modelo_externo).__name__}"