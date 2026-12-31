import unittest

from tokenizer import CharacterTokenizer


class CharacterTokenizerTests(unittest.TestCase):
    def test_round_trip_preserves_unicode_and_whitespace(self) -> None:
        corpus = "Cat — cat!\n"
        tokenizer = CharacterTokenizer(corpus)

        self.assertEqual(tokenizer.decode(tokenizer.encode(corpus)), corpus)

    def test_vocabulary_is_sorted_and_has_unique_characters(self) -> None:
        tokenizer = CharacterTokenizer("caba")

        self.assertEqual(tokenizer.character_to_id, {"a": 0, "b": 1, "c": 2})
        self.assertEqual(tokenizer.encode("cab"), [2, 0, 1])

    def test_unknown_character_has_clear_error(self) -> None:
        tokenizer = CharacterTokenizer("cat")

        with self.assertRaisesRegex(ValueError, "Unknown character.*z"):
            tokenizer.encode("catz")

    def test_empty_text_round_trips(self) -> None:
        tokenizer = CharacterTokenizer("cat")

        self.assertEqual(tokenizer.encode(""), [])
        self.assertEqual(tokenizer.decode([]), "")


if __name__ == "__main__":
    unittest.main()
