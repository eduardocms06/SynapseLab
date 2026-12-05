import unittest

from src.servicos.classificador_knn import ClassificadorKNN
from src.excecoes import (
    HiperparametroInvalidoError,
    DadoInvalidoError,
    DimensoesIncompativeisError,
    ModeloNaoTreinadoError
)


class TestClassificadorKNN(unittest.TestCase):

    def test_criar_classificador(self):
        modelo = ClassificadorKNN(k=3)
        self.assertEqual(modelo.k, 3)

    def test_alterar_k(self):
        modelo = ClassificadorKNN()
        modelo.k = 5
        self.assertEqual(modelo.k, 5)

    def test_k_zero_deve_gerar_erro(self):
        with self.assertRaises(HiperparametroInvalidoError):
            ClassificadorKNN(k=0)

    def test_k_negativo_deve_gerar_erro(self):
        with self.assertRaises(HiperparametroInvalidoError):
            ClassificadorKNN(k=-1)

    def test_k_decimal_deve_gerar_erro(self):
        with self.assertRaises(HiperparametroInvalidoError):
            ClassificadorKNN(k=2.5)

    def test_k_texto_deve_gerar_erro(self):
        with self.assertRaises(HiperparametroInvalidoError):
            ClassificadorKNN(k="3")

    def test_treinar_com_tamanhos_diferentes(self):
        modelo = ClassificadorKNN()

        with self.assertRaises(DimensoesIncompativeisError):
            modelo.treinar([[1, 2], [3, 4]], ["A"])

    def test_prever_sem_treinar(self):
        modelo = ClassificadorKNN()

        with self.assertRaises(ModeloNaoTreinadoError):
            modelo.prever([[1, 2]])

    def test_treinar_e_prever(self):
        modelo = ClassificadorKNN(k=1)
        modelo.treinar([[1, 2], [8, 9]], ["A", "B"])

        resultado = modelo.prever([[1, 3]])

        self.assertEqual(resultado, ["A"])

    def test_prever_retorna_lista(self):
        modelo = ClassificadorKNN(k=1)
        modelo.treinar([[1, 2], [8, 9]], ["A", "B"])

        resultado = modelo.prever([[1, 3]])

        self.assertIsInstance(resultado, list)

    def test_str_mostra_status(self):
        modelo = ClassificadorKNN()
        self.assertIn("Não treinado", str(modelo))

    def test_repr_mostra_configuracao(self):
        modelo = ClassificadorKNN(k=3)
        self.assertEqual(repr(modelo), "ClassificadorKNN(k = 3)")

    def test_treinar_com_dados_vazios(self):
        modelo = ClassificadorKNN()

        with self.assertRaises(DadoInvalidoError):
            modelo.treinar([], [])

    def test_k_maior_que_quantidade_de_amostras(self):
        modelo = ClassificadorKNN(k=5)

        with self.assertRaises(HiperparametroInvalidoError):
            modelo.treinar([[1, 2], [3, 4]], ["A", "B"])

    def test_prever_com_dados_vazios(self):
        modelo = ClassificadorKNN(k=1)
        modelo.treinar([[1, 2], [8, 9]], ["A", "B"])

        with self.assertRaises(DadoInvalidoError):
            modelo.prever([])

    def test_prever_com_dimensoes_incompativeis(self):
        modelo = ClassificadorKNN(k=1)
        modelo.treinar([[1, 2], [8, 9]], ["A", "B"])

        with self.assertRaises(DimensoesIncompativeisError):
            modelo.prever([[1, 2, 3]])

    def test_nome_invalido(self):
        with self.assertRaises(DadoInvalidoError):
            ClassificadorKNN(nome="")

    def test_prever_com_tres_amostras_de_treino(self):
        modelo = ClassificadorKNN(k=3)
        modelo.treinar(
            [[1, 2], [2, 3], [8, 9]],
            ["A", "A", "B"]
        )

        self.assertEqual(modelo.prever([[1, 3]]), ["A"])


if __name__ == "__main__":
    unittest.main()