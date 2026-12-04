from src.dominio.estrategia import IEstrategiaDistancia, validar_pontos  # Importa a interface Strategy e a validação compartilhada


class DistanciaManhattan(IEstrategiaDistancia):
    """Estratégia concreta para cálculo da distância de Manhattan (soma das diferenças absolutas)."""

    def calcular(self, p1: list[float], p2: list[float]) -> float:
        validar_pontos(p1, p2)  # Garante que os dois pontos são válidos e compatíveis antes do cálculo
        return float(sum(abs(a - b) for a, b in zip(p1, p2)))  # Soma os valores absolutos das diferenças e converte para float
