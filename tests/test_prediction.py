import unittest

import torch

from prediction import NextTokenModel, next_token_probabilities


class NextTokenPredictionTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.model = NextTokenModel(vocabulary_size=10, embedding_size=4, context_length=6)

    def test_each_token_has_one_score_per_vocabulary_item(self) -> None:
        scores = self.model(torch.tensor([[1, 2, 3], [4, 5, 6]]))

        self.assertEqual(tuple(scores.shape), (2, 3, 10))
        self.assertTrue(torch.isfinite(scores).all())

    def test_probabilities_come_from_last_position(self) -> None:
        scores = torch.tensor([[[100.0, -100.0], [0.0, 0.0]]])

        probabilities = next_token_probabilities(scores)

        torch.testing.assert_close(probabilities, torch.tensor([[0.5, 0.5]]))
        torch.testing.assert_close(probabilities.sum(dim=-1), torch.ones(1))

    def test_future_tokens_do_not_change_earlier_scores(self) -> None:
        with torch.no_grad():
            first = self.model(torch.tensor([[1, 2, 3, 4]]))
            second = self.model(torch.tensor([[1, 2, 8, 9]]))

        torch.testing.assert_close(first[:, :2], second[:, :2])

    def test_output_layer_receives_gradients(self) -> None:
        self.model(torch.tensor([[1, 2]])).sum().backward()

        self.assertIsNotNone(self.model.output_layer.weight.grad)
        self.assertIsNotNone(self.model.transformer.token_embeddings.weight.grad)


if __name__ == "__main__":
    unittest.main()
