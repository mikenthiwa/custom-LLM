"""Create a small embedding table and look up vectors for example tokens."""

from pathlib import Path

import torch
from torch import nn

from tokenizer import CharacterTokenizer


def create_embedding_table(vocabulary_size: int, embedding_size: int) -> nn.Embedding:
    # PyTorch initializes the table's trainable weights with random values.
    return nn.Embedding(vocabulary_size, embedding_size)


def main() -> None:
    corpus_path = Path(__file__).resolve().parent / "data" / "corpus.txt"
    corpus = corpus_path.read_text(encoding="utf-8")
    tokenizer = CharacterTokenizer(corpus)

    # A seed makes this demonstration's initial values reproducible.
    torch.manual_seed(42)
    embedding_size = 4
    table = create_embedding_table(len(tokenizer.character_to_id), embedding_size)
    
    text = "cat"
    token_ids = tokenizer.encode(text)
    vectors = table(torch.tensor(token_ids))

    print(f"Vocabulary size: {len(tokenizer.character_to_id)}")
    print(f"Embedding table shape: {tuple(table.weight.shape)}")
    print(f"Text: {text}")
    print(f"Token IDs: {token_ids}")
    print("Embedding vectors:")
    for character, token_id, vector in zip(text, token_ids, vectors):
        print(f"  {character!r} (ID {token_id}): {vector.detach().tolist()}")


if __name__ == "__main__":
    main()
