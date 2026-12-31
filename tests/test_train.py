import unittest

import torch

from prediction import NextTokenModel
from tokenizer import CharacterTokenizer
from train import generate_text, make_batch, train_step


class TrainingTests(unittest.TestCase):
    def test_batch_targets_are_inputs_shifted_one_character(self) -> None:
        tokens = torch.tensor([0, 1, 2, 3, 4, 5])
        inputs, targets = make_batch(tokens, torch.tensor([0, 2]), context_length=3)

        self.assertEqual(inputs.tolist(), [[0, 1, 2], [2, 3, 4]])
        self.assertEqual(targets.tolist(), [[1, 2, 3], [3, 4, 5]])

    def test_batch_rejects_out_of_range_window(self) -> None:
        with self.assertRaisesRegex(ValueError, "start"):
            make_batch(torch.tensor([0, 1, 2, 3]), torch.tensor([1]), context_length=3)

    def test_training_step_changes_model_weights(self) -> None:
        torch.manual_seed(42)
        model = NextTokenModel(vocabulary_size=5, embedding_size=4, context_length=3)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        original_weights = model.output_layer.weight.detach().clone()
        inputs = torch.tensor([[0, 1, 2]])
        targets = torch.tensor([[1, 2, 3]])

        loss = train_step(model, optimizer, inputs, targets)

        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertFalse(torch.equal(original_weights, model.output_layer.weight))

    def test_generate_keeps_prompt_and_handles_longer_than_context(self) -> None:
        torch.manual_seed(42)
        tokenizer = CharacterTokenizer("abcd")
        model = NextTokenModel(vocabulary_size=4, embedding_size=4, context_length=3)
        weights_before = model.output_layer.weight.detach().clone()

        result = generate_text(model, tokenizer, "abcd", new_tokens=5)

        self.assertTrue(result.startswith("abcd"))
        self.assertEqual(len(result), 9)
        self.assertTrue(all(character in tokenizer.character_to_id for character in result))
        self.assertTrue(torch.equal(weights_before, model.output_layer.weight))

    def test_generate_rejects_empty_and_unknown_prompt(self) -> None:
        tokenizer = CharacterTokenizer("abc")
        model = NextTokenModel(vocabulary_size=3, embedding_size=4, context_length=3)

        with self.assertRaisesRegex(ValueError, "empty"):
            generate_text(model, tokenizer, "", new_tokens=1)
        with self.assertRaisesRegex(ValueError, "Unknown character"):
            generate_text(model, tokenizer, "z", new_tokens=1)

    def test_generate_zero_characters_returns_prompt(self) -> None:
        tokenizer = CharacterTokenizer("abc")
        model = NextTokenModel(vocabulary_size=3, embedding_size=4, context_length=3)

        self.assertEqual(generate_text(model, tokenizer, "ab", new_tokens=0), "ab")


if __name__ == "__main__":
    unittest.main()
