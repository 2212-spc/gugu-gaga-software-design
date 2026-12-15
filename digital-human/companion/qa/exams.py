"""Regression checks for dated exams. Only synthetic identities are used."""

import asyncio
import secrets
from datetime import date, timedelta
from unittest.mock import patch

from websockets.asyncio.client import connect

from companion import memory
from companion.memory import MemoryBook
from companion.qa.notebook import URL, chat, control

FIRST = "我后天还有离散数学的考试"
SECOND = "我大后天还有操作系统的考试 好难啊"
DISCRETE = "离散数学考试"
SYSTEMS = "操作系统考试"


def events(book: MemoryBook) -> list[tuple[str, str]]:
    """Read the currently stored appointments in date order."""
    return sorted((item.due, item.value) for item in book.facts if item.kind == "日程")


def check_calendar() -> None:
    """Check collisions, dates, ambiguity, edits and completion without touching disk."""
    base = date(2026, 12, 15)
    with patch.object(memory, "today", return_value=base):
        book = MemoryBook()
        for message in ("我叫小秦，下周三要考数学。", FIRST, SECOND):
            book.number += 1
            assert not book.recall(message)
            book.learn(message)
        expected = [
            ("2026-12-17", DISCRETE),
            ("2026-12-18", SYSTEMS),
            ("2026-12-23", "数学考试"),
        ]
        assert events(book) == expected, events(book)
        for query, titles in (
            ("我后天考什么？", [DISCRETE]),
            ("我大后天考什么？", [SYSTEMS]),
            ("后天和大后天分别考什么？", [DISCRETE, SYSTEMS]),
            ("离散数学是哪天考？", [DISCRETE]),
            ("我有哪些考试？", [DISCRETE, SYSTEMS, "数学考试"]),
        ):
            assert [item.value for item in book.recall(query)] == titles, query
            book.learn(query)
            assert events(book) == expected
        for message in (
            "考试改到周六",
            "改到周五",
            "我室友明天考数学",
            "数据库改到明天",
        ):
            book.learn(message)
            assert events(book) == expected, message
        book.learn("离散数学的考试改到周六了")
        assert events(book) == [expected[1], ("2026-12-19", DISCRETE), expected[2]]
        system = next(item for item in book.facts if item.value == SYSTEMS)
        book.manage(
            "edit",
            {
                "uid": system.uid,
                "value": SYSTEMS,
                "due": "2026-12-20",
            },
        )
        assert events(book)[1] == ("2026-12-20", SYSTEMS)
        book.learn("操作系统考完了")
        assert events(book)[0] == ("2026-12-15", SYSTEMS)
        book.learn("离散数学考试取消了")
        assert events(book) == [("2026-12-15", SYSTEMS), expected[2]]

        for separator in ("，", " ", ""):
            group = MemoryBook()
            group.learn(FIRST + separator + SECOND)
            assert events(group) == expected[:2], (separator, events(group))
        repeat = MemoryBook()
        repeat.learn("明天考数据库原理，后天考数据库原理")
        repeat.learn("后天考数据库原理")
        assert len({item.uid for item in repeat.facts}) == 2
        repeat.learn("数据库原理考试改到下周一")
        assert len(events(repeat)) == 2
        repeat.learn("后天的数据库原理考试改到下周一")
        assert events(repeat) == [
            ("2026-12-16", "数据库原理考试"),
            ("2026-12-21", "数据库原理考试"),
        ]
        same_day = MemoryBook()
        same_day.learn("明天考概率论，明天还有C语言的考试")
        assert len(events(same_day)) == 2
        assert len(same_day.recall("我明天考什么？")) == 2
        unnamed = MemoryBook()
        unnamed.learn("我后天有考试，大后天还有考试")
        assert len(events(unnamed)) == 2
        print("calendar regression passed")


async def check_stream() -> None:
    """Exercise local inference, durable storage and turn IDs with a disposable key."""
    key = secrets.token_hex(32)
    base = memory.today()
    async with connect(URL) as first:
        await first.recv()
        await control(first, "enable", key=key, expanded=True)
        try:
            await chat(first, "下周三我要考数学。")
            await chat(first, FIRST)
            result = await chat(first, SECOND)
            assert not result["memory_refs"]
            async with connect(URL) as second:
                await second.recv()
                loaded = await control(second, "resume", key=key)
                rows = [row for row in loaded["profile"] if row["kind"] == "日程"]
                print([row["display"] for row in rows])
                assert len(rows) == 3
                assert DISCRETE in loaded["welcome"]["text"]
                for delay, title, query in (
                    (2, DISCRETE, "我后天考什么？"),
                    (3, SYSTEMS, "大后天呢？"),
                ):
                    answer = await chat(second, query)
                    refs = answer["memory_refs"]
                    assert len(refs) == 1 and refs[0]["value"] == title
                    assert refs[0]["due"] == (base + timedelta(days=delay)).isoformat()
                    assert refs[0]["turn"] == delay
                    assert title.removesuffix("考试") in answer["answer"]
        finally:
            await control(first, "erase", key=key)
    print("exam roundtrip passed")


if __name__ == "__main__":
    check_calendar()
    asyncio.run(check_stream())
