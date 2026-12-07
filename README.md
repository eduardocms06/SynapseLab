
# SynapseLab

![Python](https://img.shields.io/badge/Python-3-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-orange)
![POO](https://img.shields.io/badge/Paradigma-POO-green)
![Status](https://img.shields.io/badge/Status-Projeto%20Acadêmico-blue)

## Sobre o projeto

O SynapseLab é um framework acadêmico de Machine Learning desenvolvido em Python, com foco na aplicação dos conceitos de Programação Orientada a Objetos, estruturas de dados, padrões de projeto e concorrência.

O sistema permite organizar conjuntos de dados, realizar operações de pré-processamento, treinar modelos de classificação, avaliar seu desempenho e exportar os resultados dos experimentos.

A arquitetura foi desenvolvida de forma modular, buscando facilitar a manutenção, a reutilização de código e a implementação de novos componentes.

## Objetivos

- Aplicar conceitos de Programação Orientada a Objetos.
- Implementar algoritmos de classificação.
- Desenvolver ferramentas de pré-processamento de dados.
- Aplicar padrões de projeto.
- Comparar o desempenho de diferentes modelos.
- Implementar avaliações sequenciais e concorrentes.
- Armazenar e exportar resultados de experimentos.

## Funcionalidades

### Dataset

Classe responsável pelo armazenamento e gerenciamento dos dados.

- Armazenamento de amostras e rótulos.
- Validação dos tipos e dimensões dos dados.
- Encapsulamento dos atributos.
- Acesso às amostras por índices.
- Divisão dos dados em treinamento e teste.
- Preservação da associação entre amostras e rótulos.

### Pré-processamento

O projeto possui uma classe abstrata chamada `Transformador`, responsável por estabelecer uma interface comum para os transformadores.

| Transformador | Descrição |
| --- | --- |
| Normalizador | Aplica a normalização Min-Max. |
| Padronizador | Utiliza a média e o desvio-padrão para alterar a escala dos dados. |
| ImputadorMedia | Substitui valores ausentes pela média da respectiva característica. |

Todos os transformadores possuem os métodos:

- `ajustar()`
- `transformar()`
- `ajustar_e_transformar()`

A separação entre ajuste e transformação permite utilizar os parâmetros calculados nos dados de treinamento para transformar os dados de teste, evitando o vazamento de dados.

### Algoritmos de classificação

| Algoritmo | Descrição |
| --- | --- |
| KNN | Classificação baseada nos K vizinhos mais próximos. |
| Centroide | Classificação baseada na proximidade ao centro de cada classe. |
| Regras | Classificação baseada em regras de decisão. |

### Estratégias de distância

O sistema permite utilizar diferentes estratégias para o cálculo de distâncias entre amostras.

- Distância Euclidiana.
- Distância Manhattan.

### Métricas de avaliação

- Acurácia.
- Precisão.
- Revocação (Recall).
- F1-score.
- Matriz de confusão.

### Concorrência

O projeto utiliza a biblioteca `threading` para implementar avaliações concorrentes.

- Comparação concorrente de modelos.
- Validação cruzada concorrente.
- Controle de acesso a recursos compartilhados.
- Registro do histórico de execução.
- Ranking dos resultados.

### Persistência

O sistema possui mecanismos de armazenamento em:

- JSON.
- CSV.

Esses formatos permitem armazenar e analisar os resultados dos experimentos.

## Arquitetura do projeto

```text
SynapseLab/
├── main.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── excecoes.py
│   │
│   ├── dominio/
│   │   ├── dataset.py
│   │   ├── modelo_base.py
│   │   ├── transformadores.py
│   │   ├── normalizador.py
│   │   ├── padronizador.py
│   │   ├── imputador_media.py
│   │   ├── estrategia.py
│   │   ├── experimento.py
│   │   └── resultado_execucao.py
│   │
│   ├── servicos/
│   │   ├── classificador_knn.py
│   │   ├── classificador_centroide.py
│   │   ├── classificador_regras.py
│   │   ├── adaptador_classificador.py
│   │   ├── distancia_euclidiana.py
│   │   ├── distancia_manhattan.py
│   │   ├── metricas.py
│   │   ├── concorrencia.py
│   │   └── sessao.py
│   │
│   ├── padroes/
│   │   ├── configuracao_global.py
│   │   └── observador_treino.py
│   │
│   └── persistencia/
│       ├── interface.py
│       └── armazenamento.py
│
├── tests/
│   ├── test_classificador_knn.py
│   ├── test_adaptador_classificador.py
│   ├── test_excecoes.py
│   ├── test_yuri.py
│   └── test_yuri_uml.py
│
└── docs/
    ├── Diagrama_UML_inicial.png
    ├── Diagrama_UML_final.png
    └── Documentação técnica
```

## Fluxo de funcionamento

```mermaid
flowchart TD
    A[Dataset] --> B[Validacao dos dados]
    B --> C[Divisao treino e teste]
    C --> D[Pre-processamento]
    D --> E[Treinamento]
    E --> F[Classificacao]
    F --> G[Metricas de avaliacao]
    G --> H[Historico e ranking]
    H --> I[Relatorios JSON e CSV]
```

## Programação Orientada a Objetos

O desenvolvimento do SynapseLab utiliza os seguintes conceitos:

| Conceito | Aplicação |
| --- | --- |
| Encapsulamento | Proteção dos atributos internos das classes. |
| Abstração | Interfaces e classes abstratas. |
| Herança | Especialização de modelos e transformadores. |
| Polimorfismo | Diferentes implementações de uma interface comum. |
| Sobrescrita | Implementação de métodos nas classes filhas. |
| Composição | Integração dos componentes nos experimentos. |
| Métodos especiais | Representação, comparação e acesso aos objetos. |
| Exceções | Tratamento de operações e dados inválidos. |

## Padrões de projeto

### Strategy

Permite alterar a estratégia de cálculo de distância utilizada pelos classificadores.

### Adapter

Permite adaptar classificadores a uma interface comum utilizada pelo sistema.

### Observer

Permite acompanhar eventos de treinamento e implementar mecanismos de monitoramento e parada antecipada.

### Singleton

Utilizado na classe `ConfiguracaoGlobal` para centralizar as configurações do sistema.

## Tecnologias utilizadas

- Python 3
- Git
- GitHub
- ABC — Abstract Base Classes
- Threading
- Unittest
- JSON
- CSV
- Math
- Random

## Instalação

### 1. Clonar o repositório

```bash
git clone https://github.com/eduardocms06/SynapseLab.git
```

### 2. Acessar a pasta do projeto

```bash
cd SynapseLab
```

### 3. Criar um ambiente virtual

```bash
python -m venv .venv
```

### 4. Ativar o ambiente virtual

Windows:

```bash
.venv\Scripts\activate
```

Linux ou macOS:

```bash
source .venv/bin/activate
```

### 5. Instalar as dependências

```bash
python -m pip install -r requirements.txt
```

## Executando o projeto

Na raiz do projeto, execute:

```bash
python main.py
```

O sistema apresentará o seguinte menu:

```text
========================================
              SYNAPSELAB
========================================

1 - Executar experimento KNN
0 - Sair
```

Ao selecionar a primeira opção, o sistema realiza um experimento utilizando diferentes valores de K, compara os resultados e identifica a melhor configuração.

Os resultados também são exportados em JSON e CSV.

## Exemplos de utilização

### Criando um Dataset

```python
from src.dominio.dataset import Dataset

X = [
    [10, 100],
    [20, 200],
    [30, 300],
    [40, 400]
]

y = ["A", "A", "B", "B"]

dataset = Dataset(X, y)

print(dataset)
print(dataset.amostras)
print(dataset.rotulos)
```

### Dividindo os dados

```python
treino, teste = dataset.dividir_treino_teste(
    proporcao_teste=0.25,
    embaralhar=True
)

print(treino)
print(teste)
```

### Normalizando os dados

```python
from src.dominio.normalizador import Normalizador

X = [
    [10, 100],
    [20, 200],
    [30, 300]
]

normalizador = Normalizador()

resultado = normalizador.ajustar_e_transformar(X)

print(resultado)
```

Resultado:

```text
[[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]
```

### Padronizando os dados

```python
from src.dominio.padronizador import Padronizador

X = [[10], [20], [30]]

padronizador = Padronizador()

resultado = padronizador.ajustar_e_transformar(X)

print(resultado)
```

### Tratando valores ausentes

```python
from src.dominio.imputador_media import ImputadorMedia

X = [
    [10, 100],
    [20, None],
    [None, 300]
]

imputador = ImputadorMedia()

resultado = imputador.ajustar_e_transformar(X)

print(resultado)
```

Resultado:

```text
[[10, 100], [20, 200.0], [15.0, 300]]
```

### Treinando um classificador KNN

```python
from src.servicos.classificador_knn import ClassificadorKNN

X_treino = [
    [1, 10],
    [2, 20],
    [8, 80],
    [9, 90]
]

y_treino = ["A", "A", "B", "B"]

modelo = ClassificadorKNN(k=3)

modelo.treinar(X_treino, y_treino)

previsoes = modelo.prever([
    [2, 20],
    [8, 80]
])

print(previsoes)
```

Resultado esperado:

```text
['A', 'B']
```

## Testes automatizados

Para executar os testes existentes no projeto:

```bash
python -m unittest discover -s tests -v
```

Caso tenha sido adicionado o arquivo de testes de integração
`teste_completo.py`, execute:

```bash
python teste_completo.py
```

Os testes de integração propostos abrangem:

- Dataset.
- Divisão de treinamento e teste.
- Normalizador.
- Padronizador.
- ImputadorMedia.
- Estratégias de distância.
- Classificadores.
- Métricas.
- Tratamento de exceções.
- Experimentos.

## Diagrama UML

O diagrama representa a organização das classes, seus relacionamentos, interfaces e hierarquias de herança.

![Diagrama UML](docs/Diagrama_UML_final.png)

## Documentação

A pasta `docs/` contém os materiais produzidos durante o desenvolvimento do projeto, incluindo:

- Diagramas UML.
- Relatórios técnicos.
- Documentação dos padrões de projeto.
- Documentação das etapas de desenvolvimento.
