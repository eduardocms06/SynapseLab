
import json
import random
import math
import traceback

from src.dominio.dataset import Dataset
from src.dominio.normalizador import Normalizador
from src.dominio.padronizador import Padronizador
from src.dominio.imputador_media import ImputadorMedia
from src.dominio.experimento import Experimento

from src.servicos.classificador_knn import ClassificadorKNN
from src.servicos.classificador_centroide import ClassificadorCentroide
from src.servicos.classificador_regras import ClassificadorRegras
from src.servicos.distancia_euclidiana import DistanciaEuclidiana
from src.servicos.distancia_manhattan import DistanciaManhattan
from src.servicos.metricas import Metrica


# Dados utilizados nos testes
X = [
    [1, 10],
    [2, 20],
    [3, 30],
    [4, 40],
    [5, 50],
    [6, 60],
    [7, 70],
    [8, 80],
    [9, 90],
    [10, 100]
]

y = [
    "A", "A", "A", "A", "A",
    "B", "B", "B", "B", "B"
]

resultados = []


def titulo(texto):
    print("\n" + "=" * 60)
    print(texto)
    print("=" * 60)


# Executa cada teste separadamente
def executar_teste(nome, funcao):
    titulo(nome)

    try:
        funcao()
        resultados.append((nome, True))
        print("\n[OK] Teste aprovado")

    except Exception as erro:
        resultados.append((nome, False))
        print(f"\n[FALHA] {type(erro).__name__}: {erro}")
        traceback.print_exc()


# 1. Teste do Dataset
def testar_dataset():

    dataset = Dataset(X, y)

    print("Dataset:", dataset)
    print("Representacao:", repr(dataset))
    print("Amostras:", dataset.amostras)
    print("Rotulos:", dataset.rotulos)

    print("Quantidade de amostras:",
          dataset.quantidade_amostras)

    print("Quantidade de caracteristicas:",
          dataset.quantidade_caracteristicas)

    print("Primeira amostra:", dataset[0])

    assert len(dataset) == 10
    assert dataset.quantidade_caracteristicas == 2
    assert dataset[0] == ([1, 10], "A")

    # Verifica a protecao dos dados
    copia = dataset.amostras
    copia[0][0] = 999

    assert dataset.amostras[0][0] == 1

    print("Encapsulamento das propriedades: OK")


# 2. Teste da divisao treino e teste
def testar_divisao():

    dataset = Dataset(X, y)

    treino, teste = dataset.dividir_treino_teste(
        proporcao_teste=0.2,
        embaralhar=True
    )

    print("Treinamento:", treino.amostras)
    print("Rotulos:", treino.rotulos)

    print("Teste:", teste.amostras)
    print("Rotulos:", teste.rotulos)

    assert len(treino) == 8
    assert len(teste) == 2

    # Verifica se as amostras continuam
    # associadas aos rotulos corretos
    for conjunto in (treino, teste):
        for amostra, rotulo in zip(
            conjunto.amostras,
            conjunto.rotulos
        ):
            assert y[X.index(amostra)] == rotulo


# 3. Teste do Normalizador
def testar_normalizador():

    dados = [
        [10, 100],
        [20, 200],
        [30, 300]
    ]

    normalizador = Normalizador()

    normalizador.ajustar(dados)
    resultado = normalizador.transformar(dados)

    print("Dados originais:", dados)
    print("Dados normalizados:", resultado)

    assert resultado == [
        [0.0, 0.0],
        [0.5, 0.5],
        [1.0, 1.0]
    ]

    # Testa coluna constante
    constante = normalizador.ajustar_e_transformar(
        [[5], [5], [5]]
    )

    assert constante == [[0.0], [0.0], [0.0]]

    print("Tratamento de coluna constante: OK")


# 4. Teste do Padronizador
def testar_padronizador():

    dados = [
        [10, 100],
        [20, 200],
        [30, 300]
    ]

    padronizador = Padronizador()

    resultado = padronizador.ajustar_e_transformar(
        dados
    )

    print("Dados originais:", dados)

    print("Dados padronizados:")

    for amostra in resultado:
        print([round(v, 4) for v in amostra])

    # Verifica media e desvio de cada coluna
    for coluna in range(2):

        valores = [
            amostra[coluna]
            for amostra in resultado
        ]

        media = sum(valores) / len(valores)

        desvio = math.sqrt(
            sum(
                (v - media) ** 2
                for v in valores
            ) / len(valores)
        )

        assert math.isclose(
            media, 0, abs_tol=1e-9
        )

        assert math.isclose(
            desvio, 1, abs_tol=1e-9
        )

    print("Media zero e desvio unitario: OK")


# 5. Teste do ImputadorMedia
def testar_imputador():

    dados = [
        [10, 100],
        [20, None],
        [None, 300]
    ]

    imputador = ImputadorMedia()

    resultado = imputador.ajustar_e_transformar(
        dados
    )

    print("Dados originais:", dados)
    print("Dados corrigidos:", resultado)

    assert resultado == [
        [10, 100],
        [20, 200],
        [15, 300]
    ]

    # Integracao da imputacao com o Dataset
    dataset = Dataset(resultado, ["A", "A", "B"])

    assert len(dataset) == 3

    print("Dataset criado apos imputacao:", dataset)


# 6. Teste das estrategias de distancia
def testar_distancias():

    ponto1 = [0, 0]
    ponto2 = [3, 4]

    euclidiana = DistanciaEuclidiana()
    manhattan = DistanciaManhattan()

    d1 = euclidiana.calcular(ponto1, ponto2)
    d2 = manhattan.calcular(ponto1, ponto2)

    print("Ponto 1:", ponto1)
    print("Ponto 2:", ponto2)

    print("Distancia Euclidiana:", d1)
    print("Distancia Manhattan:", d2)

    assert math.isclose(d1, 5)
    assert math.isclose(d2, 7)


# 7. Teste do KNN
def testar_knn():

    modelo = ClassificadorKNN(k=3)

    modelo.treinar(X, y)

    X_teste = [
        [2.5, 25],
        [8.5, 85]
    ]

    previsoes = modelo.prever(X_teste)

    print("Dados de teste:", X_teste)
    print("Previsoes:", previsoes)

    assert previsoes == ["A", "B"]

    # Testa a troca da estrategia
    modelo.definir_estrategia(
        DistanciaManhattan()
    )

    previsoes = modelo.prever(X_teste)

    print("Previsoes com Manhattan:", previsoes)

    assert previsoes == ["A", "B"]


# 8. Teste do classificador Centroide
def testar_centroide():

    modelo = ClassificadorCentroide()

    modelo.treinar(X, y)

    X_teste = [
        [2, 20],
        [9, 90]
    ]

    previsoes = modelo.prever(X_teste)

    print("Centroides:", modelo.centroide)
    print("Previsoes:", previsoes)

    assert previsoes == ["A", "B"]


# 9. Teste do classificador por Regras
def testar_regras():

    modelo = ClassificadorRegras(
        limiar=5.5,
        indice_corte=0
    )

    modelo.treinar(X, y)

    previsoes = modelo.prever([
        [2, 20],
        [9, 90]
    ])

    print("Limiar:", modelo.limiar)
    print("Previsoes:", previsoes)

    assert previsoes == ["A", "B"]


# 10. Teste das metricas
def testar_metricas():

    y_real = ["A", "A", "B", "B"]
    y_pred = ["A", "B", "B", "B"]

    acuracia = Metrica.calcular_acuracia(
        y_real, y_pred
    )

    precisao = Metrica.calcular_precisao(
        y_real, y_pred, "B"
    )

    recall = Metrica.calcular_revocacao(
        y_real, y_pred, "B"
    )

    f1 = Metrica.calcular_f1(
        y_real, y_pred, "B"
    )

    matriz = Metrica.matriz_confusao(
        y_real, y_pred
    )

    print("Acuracia:", acuracia)
    print("Precisao:", precisao)
    print("Recall:", recall)
    print("F1-score:", f1)
    print("Matriz de confusao:", matriz)

    assert math.isclose(acuracia, 0.75)
    assert math.isclose(precisao, 2 / 3)
    assert math.isclose(recall, 1.0)
    assert math.isclose(f1, 0.8)


# 11. Teste do tratamento de excecoes
def testar_excecoes():

    casos = [
        (
            "Dataset vazio",
            lambda: Dataset([], [])
        ),
        (
            "Quantidade de rotulos incorreta",
            lambda: Dataset([[1], [2]], ["A"])
        ),
        (
            "Dimensoes diferentes",
            lambda: Dataset(
                [[1], [2, 3]], ["A", "B"]
            )
        ),
        (
            "Normalizador sem ajuste",
            lambda: Normalizador().transformar(
                [[10]]
            )
        ),
        (
            "Padronizador sem ajuste",
            lambda: Padronizador().transformar(
                [[10]]
            )
        ),
        (
            "Imputador sem ajuste",
            lambda: ImputadorMedia().transformar(
                [[None]]
            )
        ),
        (
            "Coluna totalmente vazia",
            lambda: ImputadorMedia().ajustar(
                [[None], [None]]
            )
        )
    ]

    for nome, funcao in casos:

        try:
            funcao()

        except (ValueError, TypeError, RuntimeError) as erro:
            print(f"[OK] {nome}")
            print(f"     {erro}")

        else:
            raise AssertionError(
                f"Nenhuma excecao gerada: {nome}"
            )


# 12. Teste de integracao do Experimento
def testar_experimento():

    dataset = Dataset(X, y)

    experimento = Experimento(
        titulo="Teste completo SynapseLab",
        dataset=dataset,
        transformador=Normalizador()
    )

    experimento.adicionar_modelo(
        ClassificadorKNN(k=3)
    )

    experimento.adicionar_modelo(
        ClassificadorCentroide()
    )

    experimento.adicionar_modelo(
        ClassificadorRegras()
    )

    print("\nAvaliacao sequencial:")

    experimento.executar_avaliacao_sequencial()

    relatorio_sequencial = json.loads(
        experimento.gerar_relatorio_final()
    )

    print(json.dumps(
        relatorio_sequencial,
        indent=4,
        ensure_ascii=False
    ))

    print("\nAvaliacao concorrente:")

    experimento.executar_avaliacao_concorrente()

    relatorio_concorrente = json.loads(
        experimento.gerar_relatorio_final()
    )

    print(json.dumps(
        relatorio_concorrente,
        indent=4,
        ensure_ascii=False
    ))

    assert len(relatorio_sequencial["resultados"]) == 3
    assert len(relatorio_concorrente["resultados"]) == 3

    # Salva os relatorios em JSON e CSV
    experimento.salvar_relatorios(
        relatorio_concorrente
    )

    print("\nRelatorios JSON e CSV salvos!")


# Funcao principal
def main():

    random.seed(42)

    testes = [
        ("01 - Dataset", testar_dataset),
        ("02 - Divisao treino e teste", testar_divisao),
        ("03 - Normalizador", testar_normalizador),
        ("04 - Padronizador", testar_padronizador),
        ("05 - ImputadorMedia", testar_imputador),
        ("06 - Estrategias de distancia", testar_distancias),
        ("07 - Classificador KNN", testar_knn),
        ("08 - Classificador Centroide", testar_centroide),
        ("09 - Classificador Regras", testar_regras),
        ("10 - Metricas", testar_metricas),
        ("11 - Tratamento de excecoes", testar_excecoes),
        ("12 - Experimento completo", testar_experimento)
    ]

    for nome, funcao in testes:
        executar_teste(nome, funcao)

    titulo("RESUMO FINAL")

    for nome, aprovado in resultados:

        status = "APROVADO" if aprovado else "FALHOU"

        print(f"{nome}: {status}")

    aprovados = sum(
        aprovado for _, aprovado in resultados
    )

    total = len(resultados)

    print(f"\nTotal de testes: {total}")
    print(f"Aprovados: {aprovados}")
    print(f"Falhas: {total - aprovados}")
    print(f"Taxa de sucesso: {aprovados / total:.2%}")


if __name__ == "__main__":
    main()
