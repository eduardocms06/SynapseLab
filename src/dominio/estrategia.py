from abc import ABC, abstractmethod  # Importa ferramentas para definir a interface abstrata
from src.excecoes import DadoInvalidoError, DimensoesIncompativeisError  # Importa exceções customizadas do projeto


def validar_pontos(p1: list[float], p2: list[float]) -> None:
    """Valida se os dois pontos possuem o mesmo tamanho e apenas valores numéricos."""
    try:  # Tenta medir o tamanho das duas sequências recebidas
        tam_p1 = len(p1)  # Obtém a quantidade de coordenadas do primeiro ponto
        tam_p2 = len(p2)  # Obtém a quantidade de coordenadas do segundo ponto
    except TypeError as erro:  # Captura erro caso p1 ou p2 não sejam sequências válidas
        raise DadoInvalidoError("Os pontos devem ser sequências numéricas válidas.") from erro  # Relança usando exceção do domínio

    if tam_p1 != tam_p2:  # Verifica se os dois pontos têm a mesma quantidade de dimensões
        raise DimensoesIncompativeisError(  # Lança erro caso os pontos tenham tamanhos diferentes
            f"Os pontos possuem dimensões incompatíveis: {tam_p1} e {tam_p2}."
        )

    for valor in (*p1, *p2):  # Percorre cada coordenada dos dois pontos para checar o tipo
        if isinstance(valor, bool) or not isinstance(valor, (int, float)):  # Rejeita booleanos e valores não numéricos
            raise DadoInvalidoError("Os pontos devem conter apenas valores numéricos.")  # Lança erro se encontrar dado inválido


class IEstrategiaDistancia(ABC):
    """Interface do padrão Strategy para cálculo de distância entre dois pontos."""

    @abstractmethod  # Obriga todas as estratégias concretas a implementarem este método
    def calcular(self, p1: list[float], p2: list[float]) -> float:
        """Calcula a distância entre os pontos p1 e p2."""
        ...  # Define apenas a assinatura do contrato da interface
