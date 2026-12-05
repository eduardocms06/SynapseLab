"""Interface e observadores de eventos de treinamento (padrao Observer)."""
from src.excecoes import HiperparametroInvalidoError
from abc import ABC, abstractmethod
from copy import deepcopy
import threading

from src.padroes.configuracao_global import ConfiguracaoGlobal


# Interface abstrata comum a todos os observadores de treinamento.
class IObservadorTreino(ABC):
    """Contrato dos componentes que acompanham um Experimento."""

    @abstractmethod
    def atualizar(self, evento):
        """Recebe um evento com pelo menos a chave 'tipo'."""

    # Por padrao, observar um evento nao solicita a parada.
    @property
    def parada_solicitada(self):
        """Por padrao, um observador nao interrompe o experimento."""
        return False


# Observador que guarda os eventos e pode mostra-los no terminal.
class LoggerTreino(IObservadorTreino):
    """Guarda os eventos e pode apresenta-los no terminal."""

    # Prepara o historico de eventos e um Lock para protegê-lo.
    def __init__(self, exibir_console=True):
        self.__eventos = []
        self.__trava = threading.Lock()
        self.__exibir_console = exibir_console

    # Devolve uma copia dos eventos ja recebidos.
    @property
    def eventos(self):
        with self.__trava:
            return deepcopy(self.__eventos)

    # Registra cada evento e decide como exibi-lo conforme o nivel de log.
    def atualizar(self, evento):
        tipo = evento.get("tipo", "evento")
        with self.__trava:
            self.__eventos.append(deepcopy(evento))
            nivel = ConfiguracaoGlobal().nivel_log
            if not self.__exibir_console or nivel == "SILENCIOSO":
                return
            if nivel in ("WARNING", "ERROR") and tipo != "erro_experimento":
                return
            if nivel == "INFO" and tipo == "inicio_etapa":
                return
            # Exibe detalhes de acuracia, tempo e fold ao concluir uma etapa.
            if tipo == "etapa_concluida":
                resultado = evento.get("resultado", {})
                nome = resultado.get("nome_modelo", resultado.get("modelo", "Modelo"))
                acuracia = resultado.get("acuracia")
                tempo = resultado.get("tempo_segundos")
                resumo = f"[TREINO] {nome} concluido"
                if evento.get("fold") is not None:
                    resumo += f" (fold {evento['fold']})"
                if acuracia is not None:
                    resumo += f" | acuracia: {acuracia:.2%}"
                if tempo is not None:
                    resumo += f" | tempo: {tempo:.4f}s"
                print(resumo)
            else:
                print(f"[TREINO] {tipo}: {evento.get('titulo', 'Experimento')}")


# Observador que solicita interromper novos lotes se necessario.
class MonitorParadaAntecipada(IObservadorTreino):
    """Solicita parar novos lotes ao atingir a meta ou ficar sem melhora."""

    # Valida as regras de parada e inicializa o estado de monitoramento.
    def __init__(self, paciencia=3, melhoria_minima=0.0, acuracia_alvo=None):
        if type(paciencia) is not int or paciencia < 1:
            raise HiperparametroInvalidoError("paciencia deve ser um inteiro positivo.")
        if not 0 <= melhoria_minima <= 1:
            raise HiperparametroInvalidoError("melhoria_minima deve estar entre 0 e 1.")
        if acuracia_alvo is not None and not 0 <= acuracia_alvo <= 1:
            raise HiperparametroInvalidoError("acuracia_alvo deve estar entre 0 e 1.")
        self.__paciencia = paciencia
        self.__melhoria_minima = melhoria_minima
        self.__acuracia_alvo = acuracia_alvo
        self.__trava = threading.Lock()
        self.__parada = threading.Event()
        self.__melhor_acuracia = None
        self.__sem_melhoria = 0

    # Expõe o sinal de parada e a melhor acuracia registrada.
    @property
    def parada_solicitada(self):
        return self.__parada.is_set()

    @property
    def melhor_acuracia(self):
        with self.__trava:
            return self.__melhor_acuracia

    # Analisa os eventos recebidos para controlar a parada antecipada.
    def atualizar(self, evento):
        tipo = evento.get("tipo")
        # Reinicia o monitoramento quando um experimento comeca.
        if tipo == "inicio_experimento":
            with self.__trava:
                self.__melhor_acuracia = None
                self.__sem_melhoria = 0
                self.__parada.clear()
            return
        # Considera somente eventos com resultado de uma etapa concluida.
        if tipo != "etapa_concluida":
            return
        resultado = evento.get("resultado", {})
        acuracia = resultado.get("acuracia")
        if acuracia is None:
            return
        # Atualiza a melhor acuracia ou conta etapas sem melhoria.
        with self.__trava:
            if self.__melhor_acuracia is None or acuracia > self.__melhor_acuracia + self.__melhoria_minima:
                self.__melhor_acuracia = acuracia
                self.__sem_melhoria = 0
            else:
                self.__sem_melhoria += 1
            # Aciona a parada ao atingir a meta ou esgotar a paciencia.
            if (self.__acuracia_alvo is not None and acuracia >= self.__acuracia_alvo) or (
                self.__sem_melhoria >= self.__paciencia
            ):
                self.__parada.set()
