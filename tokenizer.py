"""Turn characters from our corpus into token IDs and back again."""

from pathlib import Path


class CharacterTokenizer:
    def __init__(self, corpus: str) -> None:
        # Each unique character gets a stable ID as long as the corpus stays the same.
        characters = sorted(set(corpus))
        self.character_to_id = {
            character: index for index, character in enumerate(characters)
        }
        self.id_to_character = {
            index: character for character, index in self.character_to_id.items()
        }

    def encode(self, text: str) -> list[int]:
        token_ids = []
        for character in text:
            if character not in self.character_to_id:
                raise ValueError(f"Unknown character: {character!r}")
            token_ids.append(self.character_to_id[character])
        return token_ids

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self.id_to_character[token_id] for token_id in token_ids)


def main() -> None:
    corpus_path = Path(__file__).resolve().parent / "data" / "corpus.txt"
    corpus = corpus_path.read_text(encoding="utf-8")
    tokenizer = CharacterTokenizer(corpus)

    example = "cat"
    token_ids = tokenizer.encode(example)

    print(f"Vocabulary size: {len(tokenizer.character_to_id)}")
    print(f"Character to ID mapping: {tokenizer.character_to_id}")
    print(f"Text: {example}")
    print(f"Token IDs: {token_ids}")
    print(f"Decoded: {tokenizer.decode(token_ids)}")


if __name__ == "__main__":
    main()
