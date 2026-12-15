"""Isolated regression checks for the companion memory notebook."""

import asyncio
import json
import os
import secrets
import tempfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import uuid4

from websockets.asyncio.client import ClientConnection, connect

from companion import memory
from companion.insight import Conversation
from companion.keepsakes import resolve_day

PORT = os.getenv("TEST_PORT", "18648")
URL = f"ws://127.0.0.1:{PORT}/ws"


def calendar_test() -> None:
    """Check cross-day greetings, corrections, sources, consent and retention."""
    first = date(2026, 12, 15)
    assert resolve_day("下周三", first) == date(2026, 12, 23)
    assert resolve_day("明天", date(2026, 12, 31)) == date(2027, 1, 1)
    assert resolve_day("2月31日", first) is None
    with (
        tempfile.TemporaryDirectory(dir=Path.cwd()) as folder,
        patch.object(memory, "STORE", Path(folder) / "test.sqlite"),
        patch.object(memory, "today", return_value=first) as clock,
    ):
        key = secrets.token_hex(32)
        other = secrets.token_hex(32)
        book = Conversation()
        book.number = 1
        book.learn("我叫小秦，下周三要参加数学考试，最近压力很大。", "anxiety")
        assert not memory.STORE.exists()
        assert {item.kind for item in book.facts} == {"称呼", "日程", "心情"}
        book.number = 2
        book.learn("我室友叫小林，我的生日是6月8日，我喜欢摄影。")
        book.configure("enable", key)
        legacy = Conversation()
        legacy.configure("resume", key)
        assert [item.value for item in legacy.facts] == ["摄影"]
        book.configure("expand", key)
        clock.return_value = first + timedelta(days=1)
        second = Conversation()
        second.configure("resume", key)
        print("day two", second.welcome()["text"])
        assert (
            "小秦" in second.welcome()["text"]
            and "数学考试" in second.welcome()["text"]
        )
        assert second.recall("我室友叫什么？")[0].value == "室友 · 小林"
        assert second.recall("我之前心情怎么样？")[0].topic == "数学考试"
        assert second.recall("我的生日是哪天？")[0].value == "6月8日"
        second.number = 1
        assert second.recall("还没准备好呢")[0].value == "数学考试"
        second.learn("数学考试推迟到下周五了。")
        events = [item for item in second.facts if item.kind == "日程"]
        assert len(events) == 1 and events[0].due == "2026-12-25"
        assert book.refresh()
        assert book.recall("我的数学考试在哪天？")[0].session == second.sid
        for text in (
            "如果我叫小明",
            "我同学明天有比赛",
            "我叫什么名字？",
            "我叫啥",
            "别记住这件事，我的生日是5月1号",
            "我室友喜欢打篮球",
        ):
            previous = list(second.facts)
            second.learn(text)
            assert second.facts == previous, text
        second.number += 1
        assert second.recall("终于考完了")[0].value == "数学考试"
        second.learn("终于考完了")
        assert "数学考试" not in second.welcome()["text"]
        clock.return_value = first + timedelta(days=7)
        second.refresh()
        assert not any(item.kind == "心情" for item in second.facts)
        unknown = Conversation()
        unknown.configure("resume", other)
        assert not unknown.facts
        second.configure("erase", key)
        assert book.refresh() and not book.facts and not book.token
        print("calendar, retention, isolation and erasure passed")


async def control(
    socket: ClientConnection,
    action: str,
    **data: Any,
) -> dict[str, Any]:
    """Send one user-authorized memory control to the disposable test profile."""
    await socket.send(json.dumps({"type": "memory_mode", "action": action, **data}))
    result = json.loads(await socket.recv())
    assert not result.get("error"), result
    return result


async def chat(socket: ClientConnection, message: str) -> dict[str, Any]:
    """Collect the streaming reply and check exact provenance without audio."""
    request = str(uuid4())
    await socket.send(json.dumps({"id": request, "text": message, "voice": False}))
    decision: dict[str, Any] = {}
    answer = ""
    async with asyncio.timeout(20):
        while True:
            event = json.loads(await socket.recv())
            assert event["id"] == request and event["type"] != "error", event
            if event.get("step") == "safety":
                decision = event
            if event["type"] == "text":
                answer += event["content"]
            if event["type"] == "done":
                break
    assert answer and decision
    print(message, [item["value"] for item in decision["memory_refs"]], answer)
    return dict(decision, answer=answer)


async def live_test() -> None:
    """Check real local inference, cross-session provenance, edits and forgetting."""
    key = secrets.token_hex(32)
    async with connect(URL) as first:
        session = json.loads(await first.recv())["sid"]
        await control(first, "enable", key=key, expanded=True)
        before = await chat(first, "我叫小秦，下周三要参加数学考试，最近压力很大。")
        assert not before["memory_refs"]
        ownership = await chat(first, "我室友叫小林，我喜欢摄影。")
    async with connect(URL) as second:
        await second.recv()
        try:
            loaded = await control(second, "resume", key=key)
            assert "小林喜欢摄影" not in ownership["answer"]
            print("welcome", loaded["welcome"]["text"])
            recalled = await chat(second, "你还记得我叫什么，什么时候考试吗？")
            assert all(item["session"] == session for item in recalled["memory_refs"])
            assert {"小秦", "数学考试"} <= {
                entry["value"] for entry in recalled["memory_refs"]
            }
            due = next(
                entry["due"]
                for entry in recalled["memory_refs"]
                if entry["kind"] == "日程"
            )
            expected = date.fromisoformat(due)
            assert "小秦" in recalled["answer"]
            assert any(
                marker in recalled["answer"]
                for marker in (
                    f"{expected.month}月{expected.day}",
                    "下周三",
                    "下星期三",
                    "下个星期三",
                )
            )
            related = await chat(second, "你还记得我室友叫什么，我自己喜欢什么吗？")
            assert {"室友 · 小林", "摄影"} <= {
                entry["value"] for entry in related["memory_refs"]
            }
            assert "小林喜欢摄影" not in related["answer"]
            name = next(item for item in loaded["profile"] if item["kind"] == "称呼")
            updated = await control(second, "edit", uid=name["uid"], value="小乔")
            edited = next(item for item in updated["profile"] if item["kind"] == "称呼")
            assert edited["edited"] and edited["ref"] == name["ref"]
            assert "小乔" in (await chat(second, "我叫什么？"))["answer"]
            await control(second, "delete", uid=edited["uid"])
            forgotten = await chat(second, "我叫什么？")
            assert all(
                name not in forgotten["answer"]
                for name in ("小秦", "小乔", "小林", "栖光")
            )
            assert not any(item["kind"] == "称呼" for item in forgotten["memory_refs"])
            reduced = await control(second, "basic")
            assert [item["value"] for item in reduced["profile"]] == ["摄影"]
        finally:
            await control(second, "erase", key=key)
    async with connect(URL) as third:
        await third.recv()
        assert not (await control(third, "resume", key=key))["profile"]
    print("live notebook roundtrip passed")


if __name__ == "__main__":
    calendar_test()
    asyncio.run(live_test())
