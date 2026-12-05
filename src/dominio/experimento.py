"""Coordena experimentos com modelos, historico e avaliacao concorrente."""
import json
from copy import deepcopy
from pathlib import Path
import threading

from src.excecoes import DadoInvalidoError, DimensoesIncompativeisError, HiperparametroInvalidoError
from src.persistencia.armazenamento import PersistenciaCSV, PersistenciaJSON
from src.padroes.configuracao_global import ConfiguracaoGlobal
from src.padroes.observador_treino import IObservadorTreino
from src.servicos.concorrencia import (
    AvaliadorConcorrente, HistoricoExecucao,
    dividir_dataset, executar_treinamentos,
)
from src.servicos.sessao import SessaoTreinamento
from src.servicos.classificador_knn import ClassificadorKNN
from src.servicos.metricas import Metrica


# Classe central que coordena modelos, avaliacoes e notificacoes.
class Experimento:
    """Coordena Dataset, modelos, avaliador, historico e persistencia."""

    # Inicializa os componentes e os dados usados pelo experimento.
    def __init__(self, titulo="Experimento", dataset=None, transformador=None,
                 *, X_treino=None, y_treino=None, X_teste=None, y_teste=None,
                 valores_k=(1, 3, 5)):
        self.__titulo = titulo
        self.__dataset = dataset
        self.__transformador = transformador
        self.__modelos = []
        self.__historico = HistoricoExecucao()
        self.__avaliador = AvaliadorConcorrente()
        self.__tempo_total = None
        # Compartilha configuracoes e prepara o controle seguro dos observadores.
        self.__configuracao = ConfiguracaoGlobal()
        self.__observadores = []
        self.__trava_observadores = threading.Lock()
        self.__parada = threading.Event()
        # Mantem o mesmo conjunto treino/teste nas comparacoes sequencial e concorrente.
        self.__dados_divididos = None
        self.__modo_legado = X_treino is not None

        # Mantem compatibilidade com a execucao antiga baseada em vetores e KNN.
        if self.__modo_legado:
            if not X_treino or not X_teste:
                raise DadoInvalidoError("Os conjuntos nao podem estar vazios.")
            if len(X_treino) != len(y_treino) or len(X_teste) != len(y_teste):
                raise DimensoesIncompativeisError("X e y possuem tamanhos diferentes.")
            valores_k = tuple(valores_k)
            if not valores_k:
                raise ValueError("Informe pelo menos um valor de K.")
            if any(type(k) is not int or k <= 0 or k % 2 == 0 or k > len(X_treino)
                   for k in valores_k):
                raise HiperparametroInvalidoError("Valor de K invalido.")
            self.__dados_legados = (X_treino, y_treino, X_teste, y_teste, valores_k)
        elif dataset is None:
            raise DadoInvalidoError("Informe um Dataset para o experimento.")

    # Disponibiliza informacoes do experimento sem expor os atributos privados.
    @property
    def titulo(self):
        return self.__titulo

    @property
    def dataset(self):
        return self.__dataset

    @property
    def historico(self):
        return self.__historico

    @property
    def modelos(self):
        return self.__modelos.copy()

    # Cadastra um observador, evitando repeticoes e acessos concorrentes.
    def inscrever(self, observador):
        """Inscreve um observador sem duplicar a mesma instancia."""
        if not isinstance(observador, IObservadorTreino):
            raise TypeError("O observador deve implementar IObservadorTreino.")
        with self.__trava_observadores:
            if observador in self.__observadores:
                return False
            self.__observadores.append(observador)
            return True

    # Remove um observador inscrito de forma segura.
    def remover(self, observador):
        """Remove um observador previamente inscrito."""
        with self.__trava_observadores:
            if observador not in self.__observadores:
                return False
            self.__observadores.remove(observador)
            return True

    # Envia o evento para cada observador e recolhe pedidos de parada.
    def notificar(self, evento):
        """Avisa os observadores fora do Lock e recolhe pedidos de parada."""
        mensagem = {"titulo": self.__titulo, **evento}
        with self.__trava_observadores:
            observadores = self.__observadores.copy()
        for observador in observadores:
            observador.atualizar(deepcopy(mensagem))
            if observador.parada_solicitada:
                self.__parada.set()

    # Informa se algum observador solicitou a parada antecipada.
    @property
    def parada_solicitada(self):
        return self.__parada.is_set()

    # Comunica o encerramento e informa se houve parada antecipada.
    def _notificar_fim(self):
        if self.__parada.is_set():
            self.notificar({"tipo": "parada_antecipada", "total_resultados": len(self.__historico)})
        self.notificar({"tipo": "fim_experimento", "total_resultados": len(self.__historico),
                        "tempo_total": self.__tempo_total})

    # Aceita apenas modelos com metodos de treinamento e previsao.
    def adicionar_modelo(self, modelo):
        if not callable(getattr(modelo, "treinar", None)) or not callable(getattr(modelo, "prever", None)):
            raise DadoInvalidoError("O modelo precisa ter treinar(X, y) e prever(X).")
        self.__modelos.append(modelo)

    # Conserva a divisao obtida do Dataset para comparacoes justas entre execucoes.
    def _dados_para_avaliacao(self):
        if self.__dados_divididos is None:
            self.__dados_divididos = dividir_dataset(self.__dataset)
        treino, teste = deepcopy(self.__dados_divididos)
        # Ajusta uma copia do transformador no treino e a aplica ao teste.
        if self.__transformador is not None:
            transformador = deepcopy(self.__transformador)
            X_treino = transformador.ajustar_e_transformar(treino[0])
            X_teste = transformador.transformar(teste[0])
            treino = X_treino, treino[1]
            teste = X_teste, teste[1]
        return treino, teste

    # Permite pedir uma nova divisao quando o Dataset ou a estrategia mudar.
    def redefinir_divisao(self):
        self.__dados_divididos = None

    # Organiza a avaliacao, escolhendo o modo sequencial ou concorrente.
    def _avaliar(self, concorrente):
        if self.__modo_legado:
            raise DadoInvalidoError("Use executar() para experimentos no formato antigo.")
        if not self.__modelos:
            raise DadoInvalidoError("Adicione ao menos um modelo antes de executar.")
        # Limpa resultados e sinais de parada antes de cada execucao.
        self.__historico = HistoricoExecucao()
        self.__tempo_total = None
        self.__parada.clear()
        # Notifica o inicio, prepara os dados e executa os modelos na sessao.
        try:
            self.notificar({"tipo": "inicio_experimento"})
            dados = self._dados_para_avaliacao()
            avaliador = self.__avaliador if concorrente else AvaliadorConcorrente(max_workers=1)
            with SessaoTreinamento(self.__titulo) as sessao:
                avaliador.comparar_modelos_paralelo(
                    self.__modelos, self.__dataset, self.__historico,
                    dados_divididos=dados,
                    ao_evento=self.notificar,
                    parada_solicitada=self.__parada.is_set,
                )
            self.__tempo_total = sessao.tempo_total
            self._notificar_fim()
            return self.__historico
        # Comunica falhas aos observadores e repassa a excecao.
        except Exception as erro:
            self.notificar({"tipo": "erro_experimento", "erro": str(erro)})
            raise

    # Oferece a avaliacao sequencial e a concorrente como opcoes publicas.
    def executar_avaliacao_sequencial(self):
        return self._avaliar(concorrente=False)

    def executar_avaliacao_concorrente(self):
        return self._avaliar(concorrente=True)

    # Converte resultados modernos e legados para um relatorio JSON uniforme.
    def gerar_relatorio_final(self):
        """Gera texto JSON a partir de objetos ResultadoExecucao ou dicts antigos."""
        registros = self.__historico.registros
        resultados = [r.para_dict() if hasattr(r, "para_dict") else r.copy()
                      for r in registros]
        # Preserva o desempate por menor K no modo antigo.
        if self.__modo_legado and resultados:
            melhor = max(resultados, key=lambda r: (r["acuracia"], -r["k"]))
        else:
            melhor = self.__historico.melhor_resultado
            if hasattr(melhor, "para_dict"):
                melhor = melhor.para_dict()
            elif isinstance(melhor, dict):
                melhor = melhor.copy()
        dados = {
            "titulo": self.__titulo,
            "resultados": resultados,
            "melhor_modelo": melhor,
            "tempo_total": self.__tempo_total,
        }
        return json.dumps(dados, ensure_ascii=False, indent=4)

    # Mantem a entrada antiga da aplicacao funcionando junto com a nova.
    def executar(self):
        if not self.__modo_legado:
            self.executar_avaliacao_concorrente()
            return json.loads(self.gerar_relatorio_final())

        X_treino, y_treino, X_teste, y_teste, valores_k = self.__dados_legados

        # Avalia um valor de K no classificador e calcula sua acuracia.
        def avaliar_k(k):
            modelo = ClassificadorKNN(k=k)
            modelo.treinar(X_treino, y_treino)
            previsoes = modelo.prever(X_teste)
            acuracia = Metrica.calcular_acuracia(y_teste, previsoes)
            return {"modelo": "KNN", "k": k, "acuracia": acuracia}

        # Reinicia o historico e executa os valores de K com controle de sessao.
        self.__parada.clear()
        self.__tempo_total = None
        self.__historico = HistoricoExecucao()
        try:
            self.notificar({"tipo": "inicio_experimento"})
            with SessaoTreinamento("Experimento KNN") as sessao:
                executar_treinamentos(
                    valores_k, avaliar_k, self.__historico,
                    ao_resultado=lambda resultado: self.notificar({
                        "tipo": "etapa_concluida",
                        "resultado": {"nome_modelo": "KNN", **resultado},
                    }),
                    parada_solicitada=self.__parada.is_set,
                    max_workers=self.__avaliador.max_workers,
                )
            self.__tempo_total = sessao.tempo_total
            # Ordena os resultados e seleciona o melhor K no modo antigo.
            resultados = sorted(self.__historico.obter_resultados(), key=lambda r: r["k"])
            melhor = max(resultados, key=lambda r: (r["acuracia"], -r["k"])) if resultados else None
            self._notificar_fim()
            return {"resultados": resultados, "melhor_modelo": melhor,
                    "tempo_total": self.__tempo_total}
        except Exception as erro:
            self.notificar({"tipo": "erro_experimento", "erro": str(erro)})
            raise

    # Salva o relatorio nos formatos JSON e CSV.
    def salvar_relatorios(self, relatorio=None):
        if relatorio is None:
            relatorio = json.loads(self.gerar_relatorio_final())
        # Usa a pasta de saida definida na configuracao global.
        diretorio = Path(self.__configuracao.diretorio_saida)
        PersistenciaJSON().salvar(relatorio, diretorio / "relatorio_experimento.json")
        PersistenciaCSV().salvar(relatorio["resultados"],
                                 diretorio / "relatorio_experimento.csv")
