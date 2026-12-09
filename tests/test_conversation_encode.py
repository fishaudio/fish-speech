import torch

from fish_speech.content_sequence import TextPart
from fish_speech.conversation import Conversation, Message


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]


def test_conversation_encode_builds_tokens_and_labels():
    conversation = Conversation(
        [Message(role="user", parts=[TextPart(text="hi")], cal_loss=True)]
    )

    encoded = conversation.encode(FakeTokenizer(), add_shift=False)

    assert encoded.tokens.dtype == torch.long
    assert encoded.tokens.shape == encoded.labels.shape
    assert encoded.tokens.numel() > 0
