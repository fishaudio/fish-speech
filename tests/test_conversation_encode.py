from fish_speech.content_sequence import TextPart
from fish_speech.conversation import Conversation, Message
from fish_speech.tokenizer import IM_END_TOKEN, IM_START_TOKEN


class FixedTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return {
            f"{IM_START_TOKEN}user\n": [11],
            "hello": [22],
            f"{IM_END_TOKEN}\n": [33],
        }[text]

    def get_token_id(self, token):
        raise AssertionError("no ignored tokens")


def test_conversation_encode_returns_parts_with_inherited_loss():
    message = Message(
        role="user",
        parts=[TextPart(text="hello")],
        cal_loss=True,
    )

    encoded = Conversation([message]).encode(FixedTokenizer(), add_shift=False)

    assert encoded.tokens.tolist() == [11, 22, 33]
    assert encoded.labels.tolist() == [-100, 22, 33]
