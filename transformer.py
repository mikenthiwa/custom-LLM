"""A small causal transformer that turns token IDs into contextual vectors."""

from pathlib import Path

import torch
from torch import nn

from embeddings import EMBEDDING_SIZE, create_embedding_table
from tokenizer import CharacterTokenizer


class CausalSelfAttention(nn.Module):
    def __init__(self, embedding_size: int, context_length: int) -> None:
        super().__init__()
        self.query = nn.Linear(embedding_size, embedding_size, bias=False)
        self.key = nn.Linear(embedding_size, embedding_size, bias=False)
        self.value = nn.Linear(embedding_size, embedding_size, bias=False)
        self.embedding_size = embedding_size
        # True marks future positions that a token must not see.
        self.register_buffer(
            "future_mask",
            torch.triu(torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1),
        )

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        sequence_length = vectors.shape[1]
        queries = self.query(vectors)
        keys = self.key(vectors)
        values = self.value(vectors)

        # Each query scores the keys; then hide future positions before softmax.
        scores = queries @ keys.transpose(-2, -1) / (self.embedding_size ** 0.5)
        scores = scores.masked_fill(self.future_mask[:sequence_length, :sequence_length], float("-inf"))
        attention_weights = torch.softmax(scores, dim=-1)
        return attention_weights @ values


class TinyTransformer(nn.Module):
    def __init__(self, vocabulary_size: int, embedding_size: int, context_length: int) -> None:
        super().__init__()
        self.context_length = context_length
        self.token_embeddings = create_embedding_table(vocabulary_size, embedding_size)
        self.position_embeddings = nn.Embedding(context_length, embedding_size)
        self.attention_norm = nn.LayerNorm(embedding_size)
        self.attention = CausalSelfAttention(embedding_size, context_length)
        self.feed_forward_norm = nn.LayerNorm(embedding_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_size, 4 * embedding_size),
            nn.ReLU(),
            nn.Linear(4 * embedding_size, embedding_size),
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError("token IDs must have shape (batch, sequence)")
        sequence_length = token_ids.shape[1]
        if sequence_length == 0 or sequence_length > self.context_length:
            raise ValueError("sequence length must be between 1 and the context length")

        positions = torch.arange(sequence_length, device=token_ids.device)
        vectors = self.token_embeddings(token_ids) + self.position_embeddings(positions)
        # Residual connections retain the input while adding each layer's output.
        vectors = vectors + self.attention(self.attention_norm(vectors))
        return vectors + self.feed_forward(self.feed_forward_norm(vectors))


def main() -> None:
    corpus_path = Path(__file__).resolve().parent / "data" / "corpus.txt"
    tokenizer = CharacterTokenizer(corpus_path.read_text(encoding="utf-8"))
    torch.manual_seed(42)
    model = TinyTransformer(
        vocabulary_size=len(tokenizer.character_to_id), embedding_size=EMBEDDING_SIZE, context_length=16
    )

    text = "cat"
    token_ids = tokenizer.encode(text)
    with torch.no_grad():
        vectors = model(torch.tensor([token_ids]))

    print(f"Text: {text}")
    print(f"Token IDs: {token_ids}")
    print(f"Output shape (batch, tokens, values): {tuple(vectors.shape)}")
    for character, vector in zip(text, vectors[0]):
        print(f"  {character!r}: {vector.tolist()}")
    print("These weights are randomly initialized; the transformer is not trained yet.")


if __name__ == "__main__":
    main()
