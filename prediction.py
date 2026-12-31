"""Predict a next character using a randomly initialized transformer."""

from pathlib import Path

import torch
from torch import nn

from embeddings import EMBEDDING_SIZE
from tokenizer import CharacterTokenizer
from transformer import TinyTransformer


class NextTokenModel(nn.Module):
    def __init__(self, vocabulary_size: int, embedding_size: int, context_length: int) -> None:
        super().__init__()
        self.transformer = TinyTransformer(vocabulary_size, embedding_size, context_length)
        # Turn each contextual vector into one score for every token in the vocabulary.
        self.output_layer = nn.Linear(embedding_size, vocabulary_size)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        contextual_vectors = self.transformer(token_ids)
        return self.output_layer(contextual_vectors)


def next_token_probabilities(scores: torch.Tensor) -> torch.Tensor:
    # The last position predicts the token that comes after the entire input.
    last_scores = scores[:, -1, :]
    return torch.softmax(last_scores, dim=-1)


def main() -> None:
    corpus_path = Path(__file__).resolve().parent / "data" / "corpus.txt"
    tokenizer = CharacterTokenizer(corpus_path.read_text(encoding="utf-8"))
    vocabulary_size = len(tokenizer.character_to_id)

    torch.manual_seed(42)
    model = NextTokenModel(vocabulary_size, embedding_size=EMBEDDING_SIZE, context_length=16)
    model.eval()

    text = "ca"
    token_ids = tokenizer.encode(text)
    with torch.no_grad():
        scores = model(torch.tensor([token_ids]))
        probabilities = next_token_probabilities(scores)[0]

    print(f"Input text: {text!r}")
    print(f"Token IDs: {token_ids}")
    print(f"Score shape (batch, tokens, vocabulary): {tuple(scores.shape)}")
    print("Most likely next characters according to the untrained model:")
    for token_id in torch.argsort(probabilities, descending=True)[:5].tolist():
        character = tokenizer.decode([token_id])
        print(f"  {character!r} (ID {token_id}): {probabilities[token_id].item():.1%}")
    print("Weights are random; these predictions are not learned yet.")


if __name__ == "__main__":
    main()
