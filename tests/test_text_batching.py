import unittest

from fish_speech.models.text2semantic.inference import group_turns_into_batches


class GroupTurnsIntoBatchesTest(unittest.TestCase):
    def test_batch_stays_within_max_bytes_after_joining(self) -> None:
        batches = group_turns_into_batches(
            ["aaaa", "bbbb", "cccc"], max_speakers=3, max_bytes=12
        )
        self.assertTrue(all(len(b.encode("utf-8")) <= 12 for b in batches))

    def test_turns_are_still_grouped(self) -> None:
        batches = group_turns_into_batches(
            ["aaaa", "bbbb", "cccc"], max_speakers=3, max_bytes=12
        )
        self.assertEqual(batches, ["aaaa\nbbbb", "cccc"])
