from src.dominio.modelo_base import ModeloBase
from src.dominio.estrategia import IEstrategiaDistancia  # Importa a interface Strategy
from src.servicos.distancia_euclidiana import DistanciaEuclidiana  # Importa a estratégia padrão de distância euclidiana
from typing import Any
from src.excecoes import HiperparametroInvalidoError, DadoInvalidoError, DimensoesIncompativeisError
class ClassificadorKNN(ModeloBase):
    def __init__(self, nome="ClassificadorKNN", k=3, estrategia: IEstrategiaDistancia | None = None):
        super().__init__(nome)
        self.k = k                                      #Quantidade de vizinhos a serem lidos
        self.estrategia = estrategia if estrategia is not None else DistanciaEuclidiana()  # Define a estratégia informada ou usa a Euclidiana como padrão
        self.__x_treino = None                          #Dados de treino guardados
        self.__y_treino = None                          #Rótulos de treinos guardados
        
    @property
    def k(self) -> int:
        """ Leitura do valor passado para K número de vizinhos configurado"""
        return self.__k
    
    @k.setter
    def k(self, valor: int) -> None:
        """ Verificação se o valor de K definido é válido antes de sua instanciação."""
            
        if isinstance(valor, bool) or not isinstance(valor, int) or (valor <= 0):  # Rejeita booleanos, não inteiros e valores menores ou iguais a zero
            raise HiperparametroInvalidoError("K deve ser um número inteiro positivo.")
        self.__k = valor

    @property
    def estrategia(self) -> IEstrategiaDistancia:
        """Retorna a estratégia de cálculo de distância configurada no modelo."""
        return self.__estrategia            # Devolve a estratégia atual armazenada no atributo privado

    @estrategia.setter
    def estrategia(self, valor: IEstrategiaDistancia) -> None:
        """Valida e define a estratégia de distância do algoritmo KNN."""
        if not isinstance(valor, IEstrategiaDistancia):                             # Garante que o objeto segue o contrato da interface IEstrategiaDistancia
            raise DadoInvalidoError("A estratégia deve implementar a interface IEstrategiaDistancia.")          # Lança erro se não for uma estratégia válida
        self.__estrategia = valor                                                                               # Atualiza a estratégia de distância usada nas previsões

    def definir_estrategia(self, estrategia: IEstrategiaDistancia) -> None:
        """Permite trocar a estratégia de distância em tempo de execução (padrão Strategy)."""
        self.estrategia = estrategia  # Reutiliza o setter para validar e aplicar a nova estratégia
        
    #Obs: Foi utilizado IA nessa parte para auxiliar na construção dos métodos de treino, previsão e calculo da distância euclidiana.
    
    def treinar(self, X: list[list[float]], y: list[Any]) -> None:
        self._validar_dados_treino(X, y)
        if self.__k > len(X):
            raise HiperparametroInvalidoError(f"Não há vizinhos suficientes: k ({self.k}) é maior que a quantidade de amostras ({len(X)}).")  # Usa exceção de hiperparâmetro e exibe apenas o tamanho de X
        
        self.__x_treino = X
        self.__y_treino = y
        self._treinado = True
       
    @property
    def qtd_amostras_treinadas(self) -> int:
        if self.__x_treino is None:
            return 0
        else:
            return len(self.__x_treino)
    
    def prever(self, x: list[list[float]]) -> list[Any]:
        #Chama o método da classe mãe para fazer a verificação
        self._garantir_treinado()
        self._validar_dados_predicao(x)  # Valida matriz numérica não vazia e compatibilidade de atributos com o treino
        resultados = []
        for amostras in x:                                                          #Pega as amostras em X para fazer os cálculos necessários de previsão da IA
            lista_de_pares = []
            if len(amostras) != len(self.__x_treino[0]):
                raise DimensoesIncompativeisError(f"O tamanho das dimensões não são equivalentes")
            for indice, ponto_de_treino in enumerate(self.__x_treino):
                dist = self.__estrategia.calcular(amostras, ponto_de_treino)  # Delega o cálculo da distância para a estratégia configurada (Strategy)
                lista_de_pares.append((dist, indice))
            
            distancia_ordenada = sorted(lista_de_pares, key=lambda par: par[0])     #Ordena os pares, para poder fazer com que as distância mais próximas sejam vizinhas.
            k_vizinhos = distancia_ordenada[: self.__k]                             #Pega somente os K vizinhos mais próximos. fatiando a lista do ínicio até K
            rotulos = [self.__y_treino[i] for _, i in k_vizinhos]                   #Pega somente os índices para buscar no y_treino os valores dos índices buscados ignorando a distância.
            vencedor = self._votar_majoritario(rotulos)                        #Conta a frequência de cada item da lista, pega o primeiro lugar depois pega a primeira posição da tupla.
            resultados.append(vencedor)
            
        return resultados
    
    def __str__(self) -> str:
        """descrever sobre o estado de um objeto atual para o usuário"""
        
        status = "Treinado" if self.__x_treino is not None else "Não treinado"
        return f"ClassificadorKNN (k = {self.k}), Status = {status}"
    
    def __repr__(self) -> str:
        """usado para depuração, facilitando a visualização da configuração do projeto."""
        
        return f"ClassificadorKNN(k = {self.k})"
