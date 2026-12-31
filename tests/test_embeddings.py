import unittest

import torch

from embeddings import create_embedding_table


class EmbeddingTests(unittest.TestCase):
    def test_token_ids_select_embedding_rows(self) -> None:
        table = create_embedding_table(vocabulary_size=3, embedding_size=4)
        token_ids = torch.tensor([2, 0, 2])

        vectors = table(token_ids)

        self.assertEqual(tuple(table.weight.shape), (3, 4))
        self.assertEqual(tuple(vectors.shape), (3, 4))
        torch.testing.assert_close(vectors[0], table.weight[2])
        torch.testing.assert_close(vectors[0], vectors[2])

    def test_embedding_weights_can_receive_gradients(self) -> None:
        table = create_embedding_table(vocabulary_size=3, embedding_size=4)

        table(torch.tensor([1])).sum().backward()

        self.assertIsNotNone(table.weight.grad)
        torch.testing.assert_close(table.weight.grad[1], torch.ones(4))


if __name__ == "__main__":
    unittest.main()
