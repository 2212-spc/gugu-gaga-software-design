"""Run offline checks for continuity and consent using synthetic conversations."""

import asyncio
import secrets
from datetime import date, timedelta
from unittest.mock import patch

from websockets.asyncio.client import connect

from companion import memory
from companion.insight import Conversation
from companion.presence import Presence, clarify
from companion.qa.notebook import URL, chat, control


def check_tone() -> None:
    """Test decay, emotional reversals and safety overrides without a real clock."""
    tone = Presence()
    tone.update("压力很大", "anxiety", 0.7, now=1)
    initial = tone.care
    tone.update("好难啊", "sadness", 0.7, now=4)
    assert 0.4 < initial < tone.care <= 1
    tone.update("嗯", "neutral", 0.2, now=6)
    assert initial < tone.care < 0.85
    tone.update("我好多了", "relaxed", 0.7, now=7)
    assert tone.care < 0.1
    tone.update("好消息", "joy", 0.7, now=9)
    assert tone.joy > 0.65 and tone.care == 0
    tone.update("好开心", "joy", 0.7, now=12, critical=True)
    assert tone.joy == 0 and tone.care >= 0.8
    tone.update("嗯", "neutral", 0.2, now=600)
    assert tone.care == 0
    assert clarify("我不焦虑了", "我不焦虑了") == "我放松"
    print("tone, relief, decay and overrides passed")


def check_greetings() -> None:
    """Test next-day care, topic control and de-duplication in memory only."""
    day = date(2026, 12, 15)
    with patch.object(memory, "today", return_value=day) as clock:
        book = Conversation()
        book.learn("我后天有离散数学考试，最近压力很大", "anxiety")
        book.learn("大后天有操作系统考试")
        assert not book.welcome()
        book.extended = True
        clock.return_value = day + timedelta(days=1)
        welcome = book.welcome()
        print(welcome["text"])
        assert "昨天" in welcome["text"] and "离散数学" in welcome["text"]
        assert {item["kind"] for item in welcome["refs"]} == {"日程", "心情"}
        book.repeat_welcome = True
        assert "考试" not in book.welcome()["text"]
        book.repeat_welcome = False
        book.learn("我不想聊离散数学了")
        assert "操作系统" in book.welcome()["text"]
        assert "离散数学" not in book.welcome()["text"]
        book.learn("不要再问我考试了")
        assert not book.welcome()
        assert len([item for item in book.facts if item.kind == "日程"]) == 2
        other = Conversation(extended=True)
        other.learn("今天我真的很难过", "sadness")
        clock.return_value = day + timedelta(days=2)
        assert "昨天" in other.welcome()["text"]
        other.learn("我已经好多了", "relaxed")
        assert not other.welcome()
        print("personal greetings, source and topic controls passed")


async def check_stream() -> None:
    """Check the actual local API and erase the test profile on exit."""
    key = secrets.token_hex(32)
    async with connect(URL) as socket:
        await socket.recv()
        await control(socket, "enable", key=key, expanded=True)
        try:
            first = await chat(socket, "我后天考离散数学，最近压力很大。")
            second = await chat(socket, "我大后天还有操作系统的考试，好难啊。")
            third = await chat(socket, "嗯，就是这样。")
            values = [item["presence"]["care"] for item in (first, second, third)]
            print("care", values)
            assert 0 < values[0] < values[2] < values[1]
            joy = await chat(socket, "我有个好消息要告诉你！")
            assert joy["presence"]["joy"] > 0.6 and joy["presence"]["care"] == 0
            stop = await chat(socket, "不想聊考试了，换个话题吧")
            assert not stop["memory_refs"] and stop["presence"]["joy"] == 0
            async with connect(URL) as fresh:
                await fresh.recv()
                restored = await control(fresh, "resume", key=key)
                assert "考试" not in restored["welcome"].get("text", "")
                assert sum(row["kind"] == "日程" for row in restored["profile"]) == 2
        finally:
            await control(socket, "erase")
        print("presence on websocket passed")


if __name__ == "__main__":
    check_tone()
    check_greetings()
    asyncio.run(check_stream())
