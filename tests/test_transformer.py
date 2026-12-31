import unittest

import torch

from embeddings import EMBEDDING_SIZE
from transformer import TinyTransformer


class TinyTransformerTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.model = TinyTransformer(vocabulary_size=10, embedding_size=EMBEDDING_SIZE, context_length=6)

    def test_returns_one_contextual_vector_per_token(self) -> None:
        output = self.model(torch.tensor([[1, 2, 3], [4, 5, 6]]))

        self.assertEqual(tuple(output.shape), (2, 3, 32))
        self.assertTrue(torch.isfinite(output).all())

    def test_future_tokens_cannot_change_earlier_vectors(self) -> None:
        with torch.no_grad():
            first = self.model(torch.tensor([[1, 2, 3, 4]]))
            second = self.model(torch.tensor([[1, 2, 8, 9]]))

        torch.testing.assert_close(first[:, :2], second[:, :2])

    def test_transformer_parameters_receive_gradients(self) -> None:
        self.model(torch.tensor([[1, 2, 3]])).square().sum().backward()

        for parameter in (self.model.token_embeddings.weight,
                          self.model.position_embeddings.weight,
                          self.model.attention.query.weight,
                          self.model.attention.key.weight,
                          self.model.attention.value.weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_context_length_is_enforced(self) -> None:
        with self.assertRaisesRegex(ValueError, "context length"):
            self.model(torch.tensor([[1, 2, 3, 4, 5, 6, 7]]))


if __name__ == "__main__":
    unittest.main()
