"""Armazena resultados e coordena avaliacoes utilizando threads."""
import threading
import time
from copy import deepcopy

from src.excecoes import (
    SynapseLabError, DadoInvalidoError, DimensoesIncompativeisError,
    HiperparametroInvalidoError,
)
from src.dominio.resultado_execucao import ResultadoExecucao
from src.padroes.configuracao_global import ConfiguracaoGlobal
from src.servicos.metricas import Metrica


# Armazena resultados compartilhados entre diferentes threads.
class HistoricoExecucao:
    """Colecao de resultados protegida com Lock."""

    # Cria a lista de registros e o Lock que protege seu acesso.
    def __init__(self):
        self.__registros = []
        self.__trava = threading.Lock()

    # Retorna uma copia dos registros para evitar mudancas externas.
    @property
    def registros(self):
        return self.obter_resultados()

    # Consulta o primeiro colocado do ranking de avaliacoes.
    @property
    def melhor_resultado(self):
        ranking = self.obter_ranking()
        return ranking[0] if ranking else None

    # Valida e registra cada resultado com protecao contra concorrencia.
    def registrar(self, resultado):
        """Registra um ResultadoExecucao; aceita dicts legados por compatibilidade."""
        if not isinstance(resultado, (ResultadoExecucao, dict)):
            raise DadoInvalidoError("O registro deve ser um ResultadoExecucao ou dict.")
        with self.__trava:
            self.__registros.append(deepcopy(resultado))

    # Classifica por maior acuracia e, no empate, menor duracao.
    def obter_ranking(self):
        def nota(item):
            if isinstance(item, ResultadoExecucao):
                return (item.acuracia, -item.tempo_segundos)
            return (item.get("acuracia", -1), -item.get("tempo_segundos", 0))

        return sorted(self.obter_resultados(), key=nota, reverse=True)

    # Permite consultar a quantidade de resultados com len().
    def __len__(self):
        with self.__trava:
            return len(self.__registros)

    # Permite acessar um resultado por indice sem expor o objeto interno.
    def __getitem__(self, idx):
        with self.__trava:
            return deepcopy(self.__registros[idx])

    def __str__(self):
        return f"HistoricoExecucao({len(self)} registros)"

    # Mantem metodos usados pela versao anterior do projeto.
    def registrar_resultado(self, resultado):
        self.registrar(resultado)

    def obter_resultados(self):
        with self.__trava:
            return deepcopy(self.__registros)

    def quantidade_resultados(self):
        return len(self)


# Distribui avaliacoes de modelos entre multiplas threads.
class AvaliadorConcorrente:
    """Executa modelos ou folds em threads com um limite de workers."""

    # Define o limite de threads e cria um Lock interno.
    def __init__(self, max_workers=None):
        if max_workers is None:
            max_workers = ConfiguracaoGlobal().max_workers
        if type(max_workers) is not int or max_workers < 1:
            raise HiperparametroInvalidoError("max_workers deve ser inteiro positivo.")
        self.__max_workers = max_workers
        self.__trava = threading.Lock()

    @property
    def max_workers(self):
        return self.__max_workers

    # Executa uma avaliacao e gera seu registro de resultado.
    def _executar_etapa_com_lock(self, modelo, dados_treino, dados_teste, historico,
                                fold=None, ao_evento=None):
        """Treina uma copia do modelo e registra seu resultado."""
        # Confere a consistencia dos conjuntos de treino e teste.
        X_treino, y_treino = dados_treino
        X_teste, y_teste = dados_teste
        if not X_treino or not X_teste:
            raise DadoInvalidoError("Dados de treino ou teste vazios.")
        if len(X_treino) != len(y_treino) or len(X_teste) != len(y_teste):
            raise DimensoesIncompativeisError("A quantidade de amostras e rotulos deve ser igual.")

        # Treina uma copia do modelo e mede o tempo de execucao.
        modelo_independente = deepcopy(modelo)
        inicio = time.perf_counter()
        modelo_independente.treinar(X_treino, y_treino)
        previsoes = modelo_independente.prever(X_teste)
        tempo = time.perf_counter() - inicio
        # Usa a classe Metrica da main para calcular os indicadores de avaliacao.
        previsoes = list(previsoes)
        if len(previsoes) != len(y_teste):
            raise DimensoesIncompativeisError("O modelo retornou uma quantidade incorreta de previsoes.")
        acuracia = Metrica.calcular_acuracia(y_teste, previsoes)
        matriz = Metrica.matriz_confusao(y_teste, previsoes)
        classes = list(dict.fromkeys(list(y_teste) + previsoes))
        # A media macro considera igualmente todas as classes, inclusive em multiclasses.
        precisao_macro = sum(Metrica.calcular_precisao(y_teste, previsoes, classe)
                             for classe in classes) / len(classes)
        revocacao_macro = sum(Metrica.calcular_revocacao(y_teste, previsoes, classe)
                              for classe in classes) / len(classes)
        f1_macro = sum(Metrica.calcular_f1(y_teste, previsoes, classe)
                       for classe in classes) / len(classes)

        # Identifica o modelo e guarda informacoes extras, como K e fold.
        nome = getattr(modelo_independente, "nome_modelo", None)
        nome = nome() if callable(nome) else type(modelo_independente).__name__
        detalhes = {
            "precisao_macro": precisao_macro,
            "revocacao_macro": revocacao_macro,
            "f1_macro": f1_macro,
            "matriz_confusao": matriz,
        }
        if fold is not None:
            detalhes["fold"] = fold
        if hasattr(modelo_independente, "k"):
            detalhes["k"] = modelo_independente.k
        registro = ResultadoExecucao(nome, acuracia, tempo, detalhes)
        # Trava do avaliador protege esta secao; historico tambem protege sua lista.
        with self.__trava:
            historico.registrar(registro)
        # Notifica o Observer quando uma etapa de avaliacao termina.
        if ao_evento is not None:
            ao_evento({"tipo": "etapa_concluida", "resultado": registro.para_dict(),
                       "fold": fold})
        return registro

    # Executa tarefas em lotes, respeitando a parada antecipada.
    def _executar_em_threads(self, tarefas, parada_solicitada=None):
        """Espera cada lote e nao inicia outros quando a parada e solicitada."""
        erros = []

        # Captura erros ocorridos dentro das threads para repassa-los depois.
        def rodar(tarefa):
            try:
                if parada_solicitada is None or not parada_solicitada():
                    tarefa()
            except Exception as erro:
                with self.__trava:
                    erros.append(erro)

        # Divide as tarefas em lotes limitados por max_workers.
        for inicio in range(0, len(tarefas), self.__max_workers):
            if parada_solicitada is not None and parada_solicitada():
                break
            lote = tarefas[inicio:inicio + self.__max_workers]
            # Inicia todas as threads do lote e espera cada uma terminar.
            threads = [threading.Thread(target=rodar, args=(t,)) for t in lote]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        # Repassa falhas das threads para quem solicitou a avaliacao.
        if erros:
            if isinstance(erros[0], SynapseLabError):
                raise erros[0]
            raise RuntimeError("Falha em uma ou mais avaliacoes concorrentes.") from erros[0]

    # Prepara uma tarefa independente para cada modelo recebido.
    def comparar_modelos_paralelo(self, modelos, dataset, historico, *, dados_divididos=None,
                                  ao_evento=None, parada_solicitada=None):
        """Avalia modelos com Dataset ou com dados de treino/teste ja preparados."""
        if dados_divididos is None:
            treino, teste = dividir_dataset(dataset)
        else:
            treino, teste = dados_divididos
        tarefas = [
            (lambda modelo=modelo: self._executar_etapa_com_lock(
                modelo, treino, teste, historico, ao_evento=ao_evento))
            for modelo in modelos
        ]
        self._executar_em_threads(tarefas, parada_solicitada)
        return historico

    # Cria folds diferentes para executar a validacao cruzada.
    def validar_cruzada_paralela(self, modelo, dataset, k_folds, historico, *,
                                ao_evento=None, parada_solicitada=None, dados_arrays=None,
                                transformador=None):
        """Valida cada fold com um transformador ajustado somente no treino."""
        # Recebe as amostras e valida a quantidade de folds.
        X, y = dados_arrays if dados_arrays is not None else obter_arrays(dataset)
        if type(k_folds) is not int or not 2 <= k_folds <= len(X):
            raise HiperparametroInvalidoError("k_folds deve estar entre 2 e a quantidade de amostras.")
        tarefas = []
        # Separa treino e teste de cada fold antes de criar as tarefas.
        for i in range(k_folds):
            idx_teste = set(range(i, len(X), k_folds))
            treino = ([X[j] for j in range(len(X)) if j not in idx_teste],
                      [y[j] for j in range(len(y)) if j not in idx_teste])
            teste = ([X[j] for j in range(len(X)) if j in idx_teste],
                     [y[j] for j in range(len(y)) if j in idx_teste])
            # Cada fold ajusta sua copia do transformador apenas com o treino.
            if transformador is not None:
                transformador_fold = deepcopy(transformador)
                X_treino = transformador_fold.ajustar_e_transformar(treino[0])
                X_teste = transformador_fold.transformar(teste[0])
                treino = (X_treino, treino[1])
                teste = (X_teste, teste[1])
            tarefas.append(lambda treino=treino, teste=teste, fold=i: self._executar_etapa_com_lock(
                modelo, treino, teste, historico, fold=fold, ao_evento=ao_evento))
        self._executar_em_threads(tarefas, parada_solicitada)
        return historico


# Converte os atributos do Dataset em listas de amostras e rotulos.
def obter_arrays(dataset):
    """Obtem amostras e rotulos do Dataset."""
    try:
        X, y = list(dataset.amostras), list(dataset.rotulos)
    except AttributeError as erro:
        raise TypeError("Dataset deve disponibilizar .amostras e .rotulos.") from erro
    if not X:
        raise DadoInvalidoError("Dataset vazio.")
    if len(X) != len(y):
        raise DimensoesIncompativeisError("Dataset com quantidades diferentes de amostras e rotulos.")
    return X, y


# Aceita os formatos de separacao previstos para o Dataset do Hugo.
def dividir_dataset(dataset):
    """Aceita (DatasetTreino, DatasetTeste) ou ((Xtr,ytr),(Xte,yte))."""
    # Converte os dados divididos para pares (X, y) de treino e teste.
    if hasattr(dataset, "dividir_treino_teste"):
        partes = dataset.dividir_treino_teste(0.2)
        if len(partes) != 2:
            raise TypeError("A divisao deve retornar (treino, teste).")
        treino, teste = partes
        if hasattr(treino, "amostras"):
            return obter_arrays(treino), obter_arrays(teste)
        if len(treino) == 2 and len(teste) == 2:
            return (list(treino[0]), list(treino[1])), (list(teste[0]), list(teste[1]))
        raise TypeError("Formato de divisao do Dataset nao reconhecido.")
    raise TypeError(
        "O Dataset precisa implementar dividir_treino_teste(proporcao_teste). "
        "Integre o Dataset do Hugo em src/dominio/dataset.py."
    )


# Preserva a execucao antiga de varias configuracoes do KNN.
def executar_treinamentos(valores_k, tarefa_treinamento, historico=None, *,
                          ao_resultado=None, parada_solicitada=None, max_workers=None):
    """Executa treinamentos legados e opcionalmente emite eventos por resultado."""
    # Inicializa o historico e valida o limite de threads.
    if historico is None:
        historico = HistoricoExecucao()
    erros = []
    trava_erros = threading.Lock()
    valores_k = list(valores_k)
    if max_workers is None:
        max_workers = len(valores_k) or 1
    if type(max_workers) is not int or max_workers < 1:
        raise HiperparametroInvalidoError("max_workers deve ser inteiro positivo.")

    # Executa cada treinamento, registra o resultado e comunica o evento.
    def executar_tarefa(k):
        try:
            if parada_solicitada is not None and parada_solicitada():
                return
            resultado = tarefa_treinamento(k)
            historico.registrar_resultado(resultado)
            if ao_resultado is not None:
                ao_resultado(resultado)
        except Exception as erro:
            with trava_erros:
                erros.append(erro)

    # Executa os valores de K em lotes e espera a conclusao das threads.
    for inicio in range(0, len(valores_k), max_workers):
        if parada_solicitada is not None and parada_solicitada():
            break
        lote = valores_k[inicio:inicio + max_workers]
        threads = [threading.Thread(target=executar_tarefa, args=(k,)) for k in lote]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if erros:
            break
    if erros:
        if isinstance(erros[0], SynapseLabError):
            raise erros[0]
        raise RuntimeError("Um ou mais treinamentos falharam.") from erros[0]
    return historico
