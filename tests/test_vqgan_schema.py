import unittest

from pydantic import ValidationError

from fish_speech.utils.schema import (
    ServeVQGANDecodeRequest,
    ServeVQGANEncodeRequest,
)


class VQGANRequestSchemaTest(unittest.TestCase):
    def test_empty_encode_batch_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            ServeVQGANEncodeRequest(audios=[])

    def test_empty_audio_bytes_are_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            ServeVQGANEncodeRequest(audios=[b""])

    def test_empty_decode_batch_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            ServeVQGANDecodeRequest(tokens=[])

    def test_non_empty_batches_still_validate(self) -> None:
        self.assertEqual(
            ServeVQGANEncodeRequest(audios=[b"RIFF...."]).audios, [b"RIFF...."]
        )
        self.assertEqual(
            ServeVQGANDecodeRequest(tokens=[[[1, 2, 3]]]).tokens, [[[1, 2, 3]]]
        )


if __name__ == "__main__":
    unittest.main()
