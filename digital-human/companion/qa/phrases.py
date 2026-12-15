"""Exercise pause selection and exact caption coverage without model inference."""

from companion.api import phrase_end


def test_phrases() -> None:
    """Keep meaningful clauses together and bound uninterrupted input."""
    sentence = "谢谢。今天想聊点轻松的，还是先把闷着的东西倒出来？"
    assert sentence[: phrase_end(sentence, True)] == "谢谢。今天想聊点轻松的，"
    assert phrase_end("谢谢。", True) == 0
    assert phrase_end("谢谢。", True, True) == 3
    for text in (
        sentence,
        "嗯，今天辛苦啦。你慢慢讲，我就在这儿陪着你。",
        "明天那场考试在上午10:30开始，记得带好自己的学生证。",
        "好。今晚就在这儿待着，你想说什么都可以。",
        "特别长的句子" * 33,
        "好！",
    ):
        parts: list[str] = []
        pending = text
        while pending:
            end = phrase_end(pending, not parts, True)
            assert 0 < end <= 48
            parts.append(pending[:end])
            pending = pending[end:]
        assert "".join(parts) == text
        assert all(not part.endswith("10:") for part in parts)


if __name__ == "__main__":
    test_phrases()
    print("Natural pauses, short responses and caption coverage passed")
