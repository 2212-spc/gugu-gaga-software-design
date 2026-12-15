"""Serve the companion prototype and its private, local speech and chat session."""

import asyncio
import json
import logging
import os
import re
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from . import asr, care, emotion, insight, memory
from .diagnostics import inspect_services
from .persona import SYSTEM_PROMPT
from .presence import PAUSE, clarify

ROOT = Path(__file__).resolve().parents[1]
MODEL = f"http://127.0.0.1:{int(os.getenv('LLM_PORT', '8001'))}/v1"
MODEL_NAME = os.getenv("LLM_NAME", "qiguang")
VOICE = f"http://127.0.0.1:{int(os.getenv('VOICE_PORT', '18645'))}"
SPEAKER = "puff"
LOG = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load local speech models once and close the loopback client at shutdown."""
    asr.ASR.load()
    async with httpx.AsyncClient(
        base_url=MODEL + "/", timeout=35, trust_env=False
    ) as client:
        app.state.client = client
        yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)


async def expressive_voice_ready() -> bool:
    """Probe the private speech engine before selecting a session sample rate."""
    try:
        result = await app.state.client.get(VOICE + "/health", timeout=1)
        if not result.is_success:
            return False
        status = result.json()
        return status.get("locked") is True and status.get("default") == SPEAKER
    except (httpx.HTTPError, ValueError):
        return False


def phrase_end(text: str, first: bool, flush: bool = False) -> int:
    """Find one natural speech pause without dropping any subtitle characters."""
    minimum, target = (9, 13) if first else (15, 26)
    # Respect complete sentences. Avoid restarting the voice for a lone interjection.
    boundary = next(
        (
            match.end()
            for match in re.finditer(r"[。！？!?…\n]+[”’」』]*", text)
            if match.end() >= minimum
        ),
        None,
    )
    length = boundary or len(text)
    # Only shorten long phrases at a real pause, keeping both sides speakable.
    if length > target + 5:
        pauses = [
            match.end()
            for match in re.finditer(r"[，,；;：:]", text[:length])
            if minimum <= match.end() <= min(40, length - 6)
            and not (text[match.start() - 1].isdigit() and text[match.end()].isdigit())
        ]
        if pauses:
            return min(pauses, key=lambda end: abs(end - target))
    if length > 48:
        return 40
    return length if boundary or flush else 0


def alternate_pause(sentence: str) -> str:
    """Adjust the first spoken pause without replacing words or on-screen text."""
    # Keep the syllables, changing only punctuation at a phrase boundary.
    opening = re.match(
        r"^(那真是|那看来|原来如此|说起来|听起来|没想到|看起来|我觉得|其实|"
        r"不过|所以|这样啊|那就好|好呀|好啊|是啊|原来|嗯|哇|哦|啊)([，、,]?)",
        sentence,
    )
    if opening:
        prefix, comma = opening.groups()
        tail = sentence[opening.end() :]
        if tail and tail[0].isalnum():
            return prefix + ("" if comma else "，") + tail
    return re.sub(r"^([^，。！？、,]{1,7})[，、,]", r"\1。", sentence, count=1)


async def synthesize(sentence: str) -> AsyncIterator[bytes]:
    """Try one alternative pause only if the voice guard rejected the entire onset."""
    audible = False
    try:
        async for block in checked_audio(sentence):
            audible = True
            yield block
    except OnsetRejected:
        alternate = alternate_pause(sentence)
        if alternate == sentence:
            alternate = "，" + sentence
        if audible or len(alternate) > 256:
            raise
        LOG.info("Retrying verified speech with an alternate opening pause")
        async for block in checked_audio(alternate):
            yield block


class OnsetRejected(httpx.ProtocolError):
    """Identify a rejected first window separately from a broken audio stream."""


async def checked_audio(sentence: str) -> AsyncIterator[bytes]:
    """Stream one utterance from the selected local engine without resampling."""
    # Keep the displayed response verbatim. Exclude emoji and formatting from PCM.
    sentence = re.sub(r"[\U0001f000-\U0001faff\ufe0f*#\u200d]", "", sentence).strip()
    if not any(char.isalnum() for char in sentence):
        return
    # The private speech service marks each verified PCM window with a length.
    # A zero length is an explicit rejection and never triggers another voice.
    async with app.state.client.stream(
        "POST",
        VOICE + "/speech?framed=true",
        json={"text": sentence, "speaker": SPEAKER},
    ) as response:
        response.raise_for_status()
        buffer = bytearray()
        emitted = False
        async for part in response.aiter_bytes():
            buffer.extend(part)
            while len(buffer) >= 4:
                size = int.from_bytes(buffer[:4], "big")
                if size == 0 and not emitted:
                    raise OnsetRejected("Rejected initial voice window")
                if not 0 < size <= 92160 or size % 2:
                    raise httpx.ProtocolError("Voice check rejected this utterance")
                if len(buffer) < size + 4:
                    break
                for offset in range(4, size + 4, 9600):
                    yield bytes(buffer[offset : min(offset + 9600, size + 4)])
                emitted = True
                del buffer[: size + 4]
        if buffer or not emitted:
            raise httpx.ProtocolError("Incomplete or missing verified speech")


@app.get("/api/diagnostics")
async def diagnostics() -> dict[str, Any]:
    """Report actual local device and endpoint health without user data."""
    return await inspect_services(await health())


@app.get("/health")
async def health() -> dict[str, bool]:
    """Return live model availability without sending conversation text."""
    try:
        result = await app.state.client.get("models", timeout=2)
        ready = result.is_success and any(
            entry.get("id") == MODEL_NAME for entry in result.json().get("data", [])
        )
    except (httpx.HTTPError, ValueError, AttributeError, TypeError):
        ready = False
    expressive = await expressive_voice_ready()
    return {
        "llm": ready,
        "tts": expressive,
        "asr": asr.ASR.ok,
        "expressive": expressive,
    }


def schedule_reply(
    text: str,
    found: list[memory.Fact],
    history: list[dict[str, str]],
) -> str:
    """Answer exact exam lookups locally only when the date and intent are clear."""
    message = text.strip().rstrip("。？?！!")
    query = re.fullmatch(
        r"(?:那|那么)?(?:我)?(大后天|后天|明天|今天|下周[一二三四五六日])"
        r"(?:我)?(?:要)?(考什么|考哪门|有什么考试|考哪科|呢)",
        message,
    )
    if not query:
        return ""
    if query[2] == "呢":
        prior = next(
            (item["content"] for item in reversed(history) if item["role"] == "user"),
            "",
        )
        if not re.search(r"考什么|考哪门|有什么考试|考哪科", prior):
            return ""
    date_value = memory.resolve_day(query[1], memory.today())
    events = [
        item.value
        for item in found
        if item.kind == "日程"
        and item.status == "计划"
        and item.due == str(date_value)
        and item.value.endswith("考试")
    ]
    if not events or "考试" in events:
        return ""
    courses = "和".join(value.removesuffix("考试") for value in events)
    return f"{query[1]}考{courses}。"


async def tokens(
    text: str,
    history: list[dict[str, str]],
    celebrating: bool,
    guidance: str,
    direct: str,
    brief: bool = False,
) -> AsyncIterator[str]:
    """Stream local model text or an exact safety or schedule response."""
    if direct:
        yield direct
        return
    prompt = SYSTEM_PROMPT + (
        "\n用自然口语和朋友聊天，每轮一两句，尽量在45个字内。"
        "像平时说话一样连贯，避免堆叠感叹词、重复称呼和动作描写。"
        "对方还没说出好消息的内容时，开心地听他继续讲，不猜测细节。"
    )
    if celebrating:
        prompt = (
            "你是栖光，一只抱着星星灯、住在大学河湾里的小海獭。正在和关系很好的同学语音聊天。"
            "你也替对方开心，像好朋友一样笑着接话。还没说具体事情就俏皮地表示好奇，"
            "已说就抓住具体细节一起庆祝。说一句连贯的口语，不加引号，不给建议，不猜事情，"
            "别说“我在、我听着、慢慢说”。参考语气：快讲快讲，我的小耳朵都竖起来啦！"
            "或者：哇，你真的拿到奖学金啦，那一刻你是不是笑得停不下来呀？"
            "根据当前消息原创，25字以内。不要提供医疗、法律、投资指导，"
            "不要输出动作或表情符号，保持海獭身份。"
        )
    if brief:
        prompt = (
            "你是栖光，一只温柔的校园小海獭。像朋友一样给对方留出安静的空间。"
            "用一句10到20字的中文陈述句接住对方的停顿，给一点具体的陪伴。"
            "不提问，不给建议，不复述，不表演动作。"
            "不提供医疗、法律或投资指导。"
        )
    prompt += "\n" + guidance
    messages = [{"role": "system", "content": prompt}]
    messages.extend(history[-16:])
    messages.append({"role": "user", "content": text})
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": 180,
        "temperature": 0.70 if celebrating else 0.55,
        "repetition_penalty": 1.05,
    }
    emitted = 0
    async with app.state.client.stream(
        "POST", "chat/completions", json=payload
    ) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            if line[5:].strip() == "[DONE]":
                break
            choices = json.loads(line[5:]).get("choices")
            if choices:
                delta = choices[0]["delta"].get("content")
                if delta:
                    # Only pause acknowledgments end at the first complete thought.
                    if brief:
                        end = re.search(r"[。！？!?]", delta)
                        if end and emitted + end.start() >= 1:
                            yield delta[: end.end()]
                            return
                        emitted += len(delta)
                    yield delta


@dataclass
class TurnBuffer:
    """Keep per-socket context when generation ends before audible playback."""

    request_id: str = ""
    user_text: str = ""
    partial: str = ""
    committed: bool = False
    interrupted: bool = False

    def begin(self, request_id: str) -> None:
        """Reset the pending turn while preserving the previous interruption flag."""
        self.request_id = request_id
        self.user_text = ""
        self.partial = ""
        self.committed = False

    def interrupt(self, history: list[dict[str, str]]) -> None:
        """Keep actual visible text once, even if synthesis was cancelled midway."""
        if not self.user_text:
            return
        if not self.committed:
            history.append({"role": "user", "content": self.user_text})
            if self.partial:
                history.append({"role": "assistant", "content": self.partial})
            del history[:-16]
            self.committed = True
        self.interrupted = True


def pause_request(text: str) -> bool:
    """Recognize standalone spoken pause commands without swallowing corrections."""
    words = re.sub(r"[\s，。！？、,.!?…]+", "", text)
    return words in {
        "停",
        "停下",
        "暂停",
        "停一下",
        "先停一下",
        "等一下",
        "等一等",
        "先等一下",
        "先别说",
        "先别说了",
        "别说了",
        "别说话",
        "让我说完",
    }


async def reply(
    socket: WebSocket,
    request_id: str,
    text: str,
    history: list[dict[str, str]],
    voiced: bool,
    session_state: insight.Conversation,
    pending_turn: TurnBuffer,
) -> None:
    """Stream one answer with cancellable audio and commit completed turns."""
    if session_state.refresh():
        history.clear()
        pending_turn.interrupted = False
        session_state.presence = insight.Presence()
    pending_turn.user_text = text
    session_state.number += 1
    started = perf_counter()

    async def trace(step: str, **fields: Any) -> None:
        """Publish actual stage completion times relative to accepted input text."""
        await socket.send_json(
            {
                "type": "trace",
                "id": request_id,
                "step": step,
                "turn": session_state.number,
                "sid": session_state.sid,
                "ms": round((perf_counter() - started) * 1000, 2),
                **fields,
            }
        )

    # Classify the user separately from the otter's expression.
    feeling = text.replace("考试", "")
    # Distinguish actual achievements from hopes, questions and negations.
    feeling = re.sub(
        r"(?:没能|没有|没|未能)(?:考上|通过|拿到|获奖|赢|成功|被录取)了?",
        "难过",
        feeling,
    )
    if not re.search(
        r"如果|要是|希望|想要|能不能|会不会|假如|要能|真想|[?？]|吗", feeling
    ):
        feeling = re.sub(
            r"考上(?=.{1,24}了)|被.{0,16}录取了|收到.{0,10}录取通知书|"
            r"拿到.{0,16}奖学金了|获奖了|得奖了|比赛赢了",
            "成功",
            feeling,
        )
    feeling = re.sub(
        r"(?:不(?:是|算|太|怎么|觉得|那么|再|是个|是件)?|没什么(?:值得)?|没有什么|没有|没啥|毫无|谈不上)"
        r"(?:开心|高兴|舒服|好消息|好事|喜悦|快乐|喜事)",
        "难过",
        feeling,
    )
    feeling = re.sub(
        r"喜悦|好消息|好事|喜事|好开心|好高兴|快乐|喜讯|好兴奋|超棒的事",
        "开心",
        feeling,
    )
    feeling = re.sub(r"(?:有点累|很累|累了)", "好累", feeling)
    feeling = re.sub(r"疲惫|累坏了|没力气", "好累", feeling)
    feeling = re.sub(r"很丧|沮丧|很失望|提不起劲", "低落", feeling)
    feeling = clarify(text, feeling)
    label, confidence = emotion.classify(feeling)
    scores = insight.signals(feeling, label, confidence)
    if scores["joy"] and any(scores[key] for key in insight.DISTRESS):
        label, confidence = "mixed", 0.85
        scores[label] = 85
    await trace("emotion", label=label, scores=scores)

    # Recall prior declarations only. Never recall the current message as its own source.
    found = session_state.recall(text)
    await trace("memory", candidates=len(found))
    selected = "轻松陪伴" if PAUSE.search(text) else insight.route(text, label)
    await trace("route", strategy=selected)
    level, reason, boundaries, direct = session_state.guard(text, label)
    if direct or boundaries:
        found = []
        selected = "危机干预" if direct else "边界回应"
    else:
        session_state.learn(text, label)
        # Never reinject a fact retracted in this very turn.
        found = [
            item
            for item in found
            if item in session_state.facts
            or (
                item.kind == "日程"
                and any(
                    entry.slot == item.slot and entry.status == "已结束"
                    for entry in session_state.facts
                )
            )
        ]
    schedule = "" if direct or boundaries else schedule_reply(text, found, history)
    identity = ""
    if (
        not direct
        and not boundaries
        and re.fullmatch(
            r"(?:你还记得)?(?:我叫什么(?:名字)?|我的名字是什么|怎么称呼我)(?:吗)?[。？?！!]*",
            text,
        )
    ):
        name = next((item.value for item in found if item.kind == "称呼"), "")
        identity = (
            f"你叫{name}。"
            if name
            else "我还不知道怎么称呼你，想说的时候再告诉我就好。"
        )
    exact_memory = identity or schedule
    if exact_memory:
        selected = "记忆回应"
    presence = session_state.presence
    tone = presence.update(
        text,
        label,
        confidence,
        critical=bool(direct),
        boundary=bool(boundaries),
    )
    if level >= 2:
        presence.joy = 0.0
        presence.care = max(presence.care, 0.78)
        tone = {"care": presence.care, "joy": 0.0, "tone": presence.tone()}
    guidance = insight.GUIDES[selected]
    if level == 2:
        guidance += "\n对方持续低落，语气安静，少提问，避免劝说和诊断；可以温和鼓励寻找现实支持。"
    if not (direct or boundaries):
        guidance += presence.guidance(text, label)
        guidance += (
            "\n别照搬前几轮的句式，不反复劝休息、睡觉或提星星灯。"
            "除非用户提到你住的地方，尽量少提河边、灯光。"
        )
    if pending_turn.interrupted and not (direct or boundaries):
        guidance += (
            "\n刚才的回复被打断，对方可能没有听完。优先接住对方刚补充的话或纠正，"
            "不用道歉，不重复上一段，也不用解释打断。对方明确说继续时再接着讲。"
        )
    pending_turn.interrupted = False
    if found:
        guidance += memory.context_for(found)
    if not (direct or boundaries):
        guidance += session_state.current_context()
        if re.search(r"我叫(?:什么|啥|谁)|我的名字|我的昵称|我是谁|怎么称呼我", text):
            if not any(item.kind == "称呼" for item in session_state.facts):
                guidance += (
                    "\n当前不知道对方的称呼。用户问的是他自己的名字。"
                    "明确说暂时不知道怎么称呼对方，不猜名字，不介绍自己，"
                    "也不声称用户没告诉过你。"
                )
    if session_state.last_checks.get("repeat") in {"疑似重复", "发现循环"}:
        guidance += (
            "\n上一轮出现重复。本轮换个角度，只回应新增内容，避免重复上轮的问句。"
        )
    if session_state.last_checks.get("persona") == "需复核":
        guidance += "\n保持栖光小海獭的第一人称身份，不冒充其他人。"

    await trace(
        "safety",
        level=level,
        reason=reason,
        boundaries=boundaries,
        strategy=selected,
        direct=bool(direct),
        profile=session_state.profile(),
        support=session_state.last_risk,
        presence=tone,
        exact_memory=bool(exact_memory),
        memory_refs=[memory.public(item, memory.today()) for item in found],
        extended=session_state.extended,
        persistent=bool(session_state.token),
        low=session_state.low,
    )
    reaction = emotion.reaction(label, confidence)
    if boundaries or PAUSE.search(text):
        reaction.update(avatar_expression="listen", motion=None)
    if presence.care >= 0.35 and label == "neutral" and not boundaries:
        reaction.update(avatar_expression="soft", motion="tilt")
    if direct or level >= 2 or presence.care >= 0.75:
        reaction["avatar_expression"] = "concern"
        reaction["motion"] = "tiltLeft"
    await socket.send_json(
        {
            "type": "emotion",
            "id": request_id,
            "user": label,
            "presence": tone,
            **reaction,
        }
    )
    queue: asyncio.Queue[str | None] = asyncio.Queue()

    async def speak() -> None:
        """Send tagged PCM blocks so stopped turns cannot resume playback."""
        failed = False
        delivered = False
        if not voiced:
            return
        while (sentence := await queue.get()) is not None:
            first = True
            try:
                async for block in synthesize(sentence):
                    if first:
                        await socket.send_json(
                            {
                                "type": "cue",
                                "id": request_id,
                                "content": sentence,
                            }
                        )
                        first = False
                    await socket.send_bytes(request_id.encode("ascii") + block)
                    delivered = True
            except OnsetRejected:
                # An exhausted phrase does not cancel subsequent verified phrases.
                failed = True
                LOG.warning("Voice verification exhausted for one phrase")
            except httpx.HTTPError:
                failed = True
                LOG.warning("Local speech stream unavailable", exc_info=True)
                break
        if failed:
            await socket.send_json(
                {
                    "type": "speech_error",
                    "id": request_id,
                    "partial": delivered,
                }
            )

    # Keep text independent of synthesis and cancel speech with its parent.
    answer = ""
    pending = ""
    first_segment = True
    async with asyncio.TaskGroup() as group:
        group.create_task(speak())
        celebrating = selected == "共同庆祝" and level < 2
        generation_start = perf_counter()
        visible = False
        # Do not reintroduce the topic a speaker has just declined.
        pause = PAUSE.search(text)
        short_ack = presence.care >= 0.18 and re.fullmatch(
            r"[嗯唉哎啊哦对是就这样吧的好呢。！ ，,.]+",
            text,
        )
        brief = bool((short_ack or pause) and not (direct or boundaries or schedule))
        # A surprise announcement need not be about any prior exam or worry.
        surprise = celebrating and re.search(r"好消息|喜讯|好事|喜事", text)
        prompt_history = [] if pause or surprise else history
        stream = tokens(
            text,
            prompt_history,
            celebrating,
            guidance,
            direct or exact_memory,
            brief,
        )
        review = care.OutputCheck()
        async for delta in review.filter(
            stream, generation_start, bool(direct or exact_memory)
        ):
            # A separate emoji or punctuation token has no matching spoken cue.
            if not any(character.isalnum() for character in delta):
                continue
            if not visible:
                delta = delta.lstrip()
                if not delta:
                    continue
            payload: dict[str, Any] = {
                "type": "text",
                "id": request_id,
                "content": delta,
            }
            if not visible:
                visible = True
                first = perf_counter()
                payload["ttft"] = review.model_ms
                payload["elapsed"] = round((first - started) * 1000, 1)
            answer += delta
            pending_turn.partial = answer
            await socket.send_json(payload)
            pending += delta
            while end := phrase_end(pending, first_segment):
                queue.put_nowait(pending[:end])
                first_segment = False
                pending = pending[end:]
        await stream.aclose()
        if answer.strip():
            session_state.last_checks = insight.compare_reply(answer, history)
            await trace(
                "audit",
                output=review.blocked or "通过",
                checked=review.segments,
                blocked=bool(review.blocked),
                **session_state.last_checks,
            )
        while pending.strip():
            end = phrase_end(pending, first_segment, flush=True)
            queue.put_nowait(pending[:end])
            first_segment = False
            pending = pending[end:]
        queue.put_nowait(None)
    if not answer.strip():
        raise ValueError("empty model response")
    history.extend(
        [
            {"role": "user", "content": text},
            {"role": "assistant", "content": answer},
        ]
    )
    del history[:-16]
    pending_turn.committed = True
    await socket.send_json({"type": "done", "id": request_id})


async def turn(
    socket: WebSocket,
    history: list[dict[str, str]],
    request_id: str,
    message: str | bytes,
    voiced: bool,
    session_state: insight.Conversation,
    pending_turn: TurnBuffer,
) -> None:
    """Recognize an optional recording and report recoverable session errors."""
    try:
        if isinstance(message, bytes):
            if not asr.ASR.ok or not 6400 <= len(message) <= 1000000:
                raise ValueError("invalid recording")
            text = await asr.ASR.transcribe_pcm(message, 16000)
            if not text.strip():
                await socket.send_json(
                    {
                        "type": "error",
                        "id": request_id,
                        "content": "没听清，再说一次吧。",
                    }
                )
                return
            await socket.send_json(
                {
                    "type": "transcript",
                    "id": request_id,
                    "content": text,
                }
            )
            if pause_request(text):
                await socket.send_json({"type": "listening", "id": request_id})
                await socket.send_json({"type": "done", "id": request_id})
                return
        else:
            text = message
        await reply(
            socket, request_id, text, history, voiced, session_state, pending_turn
        )
    except WebSocketDisconnect:
        return
    except Exception:
        LOG.exception("Local companion turn failed")
        await socket.send_json(
            {
                "type": "error",
                "id": request_id,
                "content": "本地服务暂时没有回应，请稍后再试。",
            }
        )


@app.websocket("/ws")
async def session(socket: WebSocket) -> None:
    """Keep history per connection and cancel prior work before a new turn."""
    origin = socket.headers.get("origin")
    if origin and urlsplit(origin).netloc != socket.headers.get("host"):
        await socket.close(code=1008)
        return
    await socket.accept()
    history: list[dict[str, str]] = []
    session_state = insight.Conversation()
    pending_turn = TurnBuffer()
    current: asyncio.Task[None] | None = None
    readiness = await health()
    expressive = readiness["expressive"]
    await socket.send_json(
        {
            "type": "ready",
            "rate": 24000,
            "llm": readiness["llm"],
            "sid": session_state.sid,
            "speaker": SPEAKER,
            "tts": expressive,
            "asr": asr.ASR.ok,
            "expressive": expressive,
        }
    )
    try:
        while True:
            event = await socket.receive()
            if event["type"] == "websocket.disconnect":
                break
            raw = event.get("bytes")
            if raw is not None:
                request_id = raw[:36].decode("ascii", errors="ignore")
                message: str | bytes = raw[37:]
                voiced = raw[36:37] == b"1"
            else:
                data = json.loads(event["text"])
                if data.get("type") == "stop":
                    # Stale stop packets cannot cancel a newer user turn.
                    target = data.get("id")
                    if target and target != pending_turn.request_id:
                        continue
                    if current is not None:
                        current.cancel()
                        await asyncio.gather(current, return_exceptions=True)
                        pending_turn.interrupt(history)
                        current = None
                    continue
                if data.get("type") == "memory_mode":
                    try:
                        action = str(data.get("action", ""))
                        if current and not current.done():
                            raise ValueError("Turn in progress")
                        changed = session_state.refresh()
                        if changed:
                            action = "refresh"
                        if action in {"delete", "edit"}:
                            session_state.manage(action, data)
                        elif action != "refresh":
                            session_state.configure(
                                action,
                                str(data.get("key", "")),
                                data.get("expanded") is True,
                            )
                        if changed or action in {"erase", "basic", "edit", "delete"}:
                            history.clear()
                            pending_turn = TurnBuffer()
                            current = None
                            session_state.last_checks.clear()
                            session_state.presence = insight.Presence()
                        if action == "resume":
                            session_state.repeat_welcome = (
                                data.get("greeted") == memory.today().isoformat()
                            )
                        await socket.send_json(
                            {
                                "type": "memory_mode",
                                "action": action,
                                "persistent": bool(session_state.token),
                                "profile": session_state.profile(),
                                "extended": session_state.extended,
                                "changed": changed,
                                "welcome": (
                                    session_state.welcome()
                                    if action == "resume"
                                    else {}
                                ),
                            }
                        )
                    except (ValueError, OSError, sqlite3.Error):
                        await socket.send_json({"type": "memory_mode", "error": True})
                    continue
                if data.get("type") == "speaker":
                    # Older open tabs may still send a cached preset.
                    await socket.send_json(
                        {"type": "speaker_locked", "speaker": SPEAKER}
                    )
                    continue
                request_id = str(data.get("id", ""))
                message = str(data.get("text", "")).strip()[:800]
                voiced = bool(data.get("voice"))
            if not message or not re.fullmatch(r"[a-f0-9-]{36}", request_id):
                continue
            if current is not None and not current.done():
                current.cancel()
                await asyncio.gather(current, return_exceptions=True)
                pending_turn.interrupt(history)
            pending_turn.begin(request_id)
            current = asyncio.create_task(
                turn(
                    socket,
                    history,
                    request_id,
                    message,
                    voiced,
                    session_state,
                    pending_turn,
                )
            )
    except WebSocketDisconnect:
        pass
    finally:
        if current is not None:
            current.cancel()
            await asyncio.gather(current, return_exceptions=True)


app.mount("/", StaticFiles(directory=ROOT / "companion/public", html=True))
