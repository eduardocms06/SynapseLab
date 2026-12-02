import unittest

from src.servicos.adaptador_classificador import AdaptadorClassificador
from src.dominio.modelo_base import IModelo
from src.excecoes import (
    DadoInvalidoError,
    DimensoesIncompativeisError,
    ModeloNaoTreinadoError
)


class ModeloExterno:
    def ajustar(self, X, y):
        self.treinado = True

    def classificar(self, X):
        return ["A"] * len(X)


class ModeloFitPredict:
    def fit(self, X, y):
        self.treinado = True

    def predict(self, X):
        return ["B"] * len(X)


class ModeloIncompativel:
    pass


class TestAdaptadorClassificador(unittest.TestCase):

    def test_implementa_interface(self):
        adaptador = AdaptadorClassificador(ModeloExterno())
        self.assertIsInstance(adaptador, IModelo)

    def test_adaptar_ajustar_classificar(self):
        modelo = ModeloExterno()
        adaptador = AdaptadorClassificador(modelo)
        adaptador.treinar([[1, 2]], ["A"])

        self.assertTrue(modelo.treinado)
        self.assertEqual(adaptador.prever([[3, 4]]), ["A"])

    def test_adaptar_fit_predict(self):
        modelo = ModeloFitPredict()
        adaptador = AdaptadorClassificador(modelo)
        adaptador.treinar([[1, 2]], ["B"])

        self.assertTrue(modelo.treinado)
        self.assertEqual(adaptador.prever([[3, 4]]), ["B"])

    def test_modelo_incompativel(self):
        with self.assertRaises(DadoInvalidoError):
            AdaptadorClassificador(ModeloIncompativel())

    def test_nome_modelo(self):
        adaptador = AdaptadorClassificador(ModeloExterno())
        self.assertEqual(
            adaptador.nome_modelo(),
            "Adaptador de ModeloExterno"
        )

    def test_treinar_com_dados_vazios(self):
        adaptador = AdaptadorClassificador(ModeloExterno())

        with self.assertRaises(DadoInvalidoError):
            adaptador.treinar([], [])

    def test_treinar_com_dimensoes_incompativeis(self):
        adaptador = AdaptadorClassificador(ModeloExterno())

        with self.assertRaises(DimensoesIncompativeisError):
            adaptador.treinar([[1, 2], [3, 4]], ["A"])

    def test_prever_sem_treinar(self):
        adaptador = AdaptadorClassificador(ModeloExterno())

        with self.assertRaises(ModeloNaoTreinadoError):
            adaptador.prever([[1, 2]])

    def test_prever_com_dados_vazios(self):
        adaptador = AdaptadorClassificador(ModeloExterno())
        adaptador.treinar([[1, 2]], ["A"])

        with self.assertRaises(DadoInvalidoError):
            adaptador.prever([])


if __name__ == "__main__":
    unittest.main()