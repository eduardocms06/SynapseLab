from abc import ABC, abstractmethod
from collections import Counter
from typing import Any
from src.excecoes import DimensoesIncompativeisError, DadoInvalidoError, ModeloNaoTreinadoError

class IModelo(ABC):
    """Interface que define parâmetros obrigatórios para todos os modelos do projeto."""
    
    @abstractmethod
    def treinar(self, X: list[list[float]], y: list) -> None:
        """Treina o modelo com a matriz X e rótulos y"""
        pass
    
    @abstractmethod
    def prever(self, x: list[list[float]]) -> list:
        """Realiza predições para as amostras em X"""
        pass
    
    @abstractmethod
    def nome_modelo(self) -> str:
        #Nome de identificação do modelo
        pass
class ModeloBase(IModelo):
    """Classe abstrata, herdando de IModelo, implementado aquilo que será comum em todos os classificadores."""
    def __init__(self, nome):
        super().__init__()
        if not isinstance(nome, str) or not nome.strip():
            raise DadoInvalidoError(
                f"O nome '{nome}' não é válido"
            )
        self._treinado = False
        self._nome = nome
        self._n_features = None                                     # Armazena a quantidade de atributos (colunas) aprendida no treino
        
    #Leitura dos parâmetros    
    @property    
    def nome(self) -> str:
        return self._nome
    
    @property
    def treinado(self) -> bool:
            return self._treinado
    
    def nome_modelo(self) -> str:
        #Retorna o nome definido na instanciação do __init__ de modeloBase
        return self._nome
    
    def _validar_matriz(self, matriz: list[list[float]], nome_parametro: str) -> int:
        if isinstance(matriz, (str, bytes)):                            # Rejeita strings ou bytes antes de medir len()
            raise DadoInvalidoError(
                f"O parâmetro '{nome_parametro}' deve ser uma matriz de amostras, não uma string"
            )

        try:
            qtd_amostras = len(matriz)
        except TypeError as erro:
            raise DadoInvalidoError(
                f"Os valores passados em '{nome_parametro}' devem ser uma sequência válida."
            ) from erro

        if qtd_amostras == 0:
            raise DadoInvalidoError(
                f"Os dados em '{nome_parametro}' não podem estar vazios."
            )

        qtd_features = 0
        for i, amostra in enumerate(matriz):
            if isinstance(amostra, (str, bytes)):
                raise DadoInvalidoError(
                    f"A amostra no índice {i} de '{nome_parametro}' deve ser uma sequência numérica."
                )

            try:
                qtd_colunas = len(amostra)
            except TypeError as erro:
                raise DadoInvalidoError(
                    f"A amostra no índice {i} de '{nome_parametro}' deve ser uma sequência válida."
                ) from erro

            if qtd_colunas == 0:
                raise DadoInvalidoError(
                    f"A amostra no índice {i} de '{nome_parametro}' não pode estar vazia."
                )

            if i == 0:
                qtd_features = qtd_colunas
            elif qtd_colunas != qtd_features:
                raise DimensoesIncompativeisError(
                    f"Dimensões incompatíveis em '{nome_parametro}': a amostra {i} possui {qtd_colunas} colunas, "
                    f"mas o esperado são {qtd_features}."
                )

            for j, valor in enumerate(amostra):
                if isinstance(valor, bool) or not isinstance(valor, (int, float)):
                    raise DadoInvalidoError(
                        f"Valor inválido em '{nome_parametro}[{i}][{j}]': '{valor}'. "
                        f"Todos os atributos devem ser numéricos."
                    )

        return qtd_features
    
    #Decidir alterar _votar_majoritário para ModeloBase, pois mais de um modelo utiliza esse método, facilitando assim a sua utilização
    def _votar_majoritario(self, lista: list[Any]) -> Any:
        if not lista:
            raise DadoInvalidoError(
                f"A lista, '{lista}', para votação majoritária não é válida. "
            )
        try: 
            return Counter(lista).most_common(1)[0][0]
        except TypeError as erro:
            raise DadoInvalidoError(
                "Os elementos para votação majoritária devem ser hasháveis."                # Counter exige elementos imutáveis
            ) from erro
    #Verifica se os dados estão corretos, se o tamanho de X e y são iguais.
    def _validar_dados_treino(self, X: list[list[float]], y: list[Any]):
        qtd_features = self._validar_matriz(X, "X")
        try:
            qtd_y = len(y)
        except TypeError as erro:
            raise DadoInvalidoError(
                "Os valores passados em 'y' devem ser uma sequência válida."
            ) from erro

        if qtd_y == 0:
            raise DadoInvalidoError(
                "Os dados de treino 'y' não podem estar vazios."
            )

        if len(X) != qtd_y:
            raise DimensoesIncompativeisError(
                f"Os vetores informados são incompatíveis: {len(X)} amostras em 'X' é diferente de {qtd_y} rótulos em 'y'."
            )

        self._n_features = qtd_features
        
    def _validar_dados_predicao(self, x: list[list[float]]) -> None:
        qtd_features = self._validar_matriz(x, "x")

        if self._n_features is not None and qtd_features != self._n_features:
            raise DimensoesIncompativeisError(
                f"Dimensões incompatíveis na predição: o modelo espera {self._n_features} atributos, "
                f"mas recebeu {qtd_features}."
            )
    
    #O raise ValueError é somente temporário até a criação das Exceções.
    def _garantir_treinado(self) -> None:
        if not self.treinado:
            raise ModeloNaoTreinadoError(
                f" O modelo {self.nome} ainda não foi treinado. Status: {self.treinado}"
            )
        
    #Texto ser mostrado para o usuário identificar o nome do modelo e se ele está treinado ou não através de True ou False.
    def __str__(self) -> str:
        return f"Modelo: {self.nome}, Modelo treinado ({self._treinado})"
    
    #Texto de verificação para os desenvolvedores, mostrando a representação da classe ao ser chamada.
    def __repr__(self):
        return f"ModeloBase(nome = '{self.nome}', treinado = {self._treinado})"        