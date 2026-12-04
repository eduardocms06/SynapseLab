import math  # Importa módulo matemático para cálculo de raiz quadrada
from src.dominio.estrategia import IEstrategiaDistancia, validar_pontos  # Importa a interface Strategy e a validação compartilhada


class DistanciaEuclidiana(IEstrategiaDistancia):
    """Estratégia concreta para cálculo da distância Euclidiana (linha reta)."""

    def calcular(self, p1: list[float], p2: list[float]) -> float:
        validar_pontos(p1, p2)  # Garante que os dois pontos são válidos e compatíveis antes do cálculo
        soma = sum((a - b) ** 2 for a, b in zip(p1, p2))  # Soma o quadrado da diferença entre cada par de coordenadas
        return math.sqrt(soma)  # Retorna a raiz quadrada da soma como distância final
