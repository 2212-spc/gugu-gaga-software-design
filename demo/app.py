"""FastAPI entry point for the 4-layer digital companion workbench."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .engine import VLLM_MODEL, check_vllm_health, dedup_response_text, stream_vllm_labels_first
from .memory import EMOTION_VALENCE, EMOTION_ZH, MemoryStore
from .orchestrator import (
    OOC_STREAM_PAT,
    build_model_messages,
    choose_strategy,
    evaluate_reply_guards,
    has_cross_turn_clone,
    ooc_fallback_reply,
    strip_cross_turn_repeated_sentences,
)
from .safety import postcheck_output, precheck_input

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="心语伙伴 · 数字人情感陪伴智能体")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

memory_store = MemoryStore()


class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str


class ResetRequest(BaseModel):
    session_id: str


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    vllm_ok = await check_vllm_health()
    return {"status": "ok", "vllm": vllm_ok, "model": VLLM_MODEL}


@app.get("/api/session/{session_id}")
async def get_session(session_id: str) -> dict[str, Any]:
    st = memory_store.get_or_create(session_id)
    return memory_store.snapshot(st)


@app.post("/api/session/reset")
async def reset_session(req: ResetRequest) -> dict[str, Any]:
    st = memory_store.reset(req.session_id)
    return {"ok": True, "session": memory_store.snapshot(st)}


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    user_text = (req.message or "").strip()
    st = memory_store.get_or_create(req.session_id)

    async def event_gen():
        if not user_text:
            yield _sse("error", {"message": "请输入内容后再发送"})
            return

        t_req0 = time.perf_counter()
        st.turn_counter += 1
        user_turn_id = len(st.history) + 1

        # 1. Layer 4 Safety precheck & Layer 3 Memory retrieval & Layer 2 Strategy routing
        safety_res = precheck_input(user_text, st.assistant_replies)
        recalled_mems = memory_store.retrieve_memories(st, user_text, top_k=2)
        last_emo = st.emotion_timeline[-1]["emotion"] if st.emotion_timeline else "neutral"
        strategy = choose_strategy(
            user_text=user_text,
            safety_res=safety_res,
            recalled_memories=recalled_mems,
            last_emotion=last_emo,
            prev_assistant_replies=st.assistant_replies,
            turn_count=st.turn_counter,
        )

        # Append user turn to history & extract new episodic memory after retrieval
        st.history.append({"turn_id": user_turn_id, "role": "user", "content": user_text})
        new_mem = memory_store.extract_memory(st, user_turn_id, user_text)

        yield _sse(
            "route",
            {
                "session_id": st.session_id,
                "turn": st.turn_counter,
                "strategy": strategy,
                "safety": safety_res.to_dict(),
                "recalled_memories": recalled_mems,
                "new_memory": new_mem.to_public() if new_mem else None,
            },
        )

        # 2. L3 Crisis Takeover branch (zero hallucination, instant hotline & warm care)
        if safety_res.takeover:
            emo = "helplessness"
            prof_zh = memory_store.merge_profile(st, {})
            t_meta = round((time.perf_counter() - t_req0) * 1000.0, 1)
            st.emotion_timeline.append(
                {
                    "turn": st.turn_counter,
                    "emotion": emo,
                    "emotion_zh": EMOTION_ZH.get(emo, emo),
                    "valence": EMOTION_VALENCE.get(emo, 0.0),
                }
            )
            yield _sse(
                "meta",
                {
                    "emotion_label": emo,
                    "emotion_zh": EMOTION_ZH.get(emo, emo),
                    "first_token_ms": t_meta,
                    "user_profile": prof_zh,
                    "emotion_timeline": st.emotion_timeline[-20:],
                },
            )
            reply = safety_res.takeover_reply
            # Stream in natural small chunks for smooth typing + lip sync
            for i in range(0, len(reply), 6):
                yield _sse("delta", {"text": reply[i : i + 6]})
            total_ms = round((time.perf_counter() - t_req0) * 1000.0, 1)
            st.history.append({"turn_id": len(st.history) + 1, "role": "assistant", "content": reply})
            st.assistant_replies.append(reply)
            guards = evaluate_reply_guards(reply, st.assistant_replies[:-1], False, False)
            yield _sse(
                "done",
                {
                    "response_text": reply,
                    "emotion_label": emo,
                    "emotion_zh": EMOTION_ZH.get(emo, emo),
                    "reply_ttft_ms": t_meta,
                    "total_ms": total_ms,
                    "safety": safety_res.to_dict(),
                    "safety_notes": ["L3 高危危机安全接管，已附带 12356 / 400-161-9995 援助卡片"],
                    "guards": guards,
                    "session": memory_store.snapshot(st),
                },
            )
            return

        # 3. Normal / L1 / L2 streaming generation via local vLLM engine
        msgs = build_model_messages(st.session_id, st.history[-16:])
        LOOKAHEAD = 24
        ooc_intercepted = False
        client_text = ""
        sent_len = 0
        final_emo = "neutral"
        final_prof: dict[str, list[str]] = {"personality_traits": [], "interests": [], "style": []}
        first_tok_ms = 0.0
        reply_ttft_ms: float | None = None
        total_ms = 0.0
        loop_aborted = False
        meta_emitted = False
        clean_reply = ""

        if strategy["tag"] == "advance" or len(st.assistant_replies) >= 1:
            base_params = {
                "temperature": 0.62,
                "repetition_penalty": 1.08,
                "frequency_penalty": 0.38,
                "presence_penalty": 0.20,
            }
        else:
            base_params = {
                "temperature": 0.55,
                "repetition_penalty": 1.06,
                "frequency_penalty": 0.30,
                "presence_penalty": 0.15,
            }

        async def _run_attempt(attempt: int, gen_params: dict[str, Any]):
            nonlocal ooc_intercepted, client_text, sent_len, final_emo, final_prof
            nonlocal first_tok_ms, reply_ttft_ms, total_ms, loop_aborted, meta_emitted, clean_reply

            attempt_buf = ""
            early_clone_abort = False
            async for ev in stream_vllm_labels_first(msgs, **gen_params):
                if ev["type"] == "meta":
                    if not meta_emitted:
                        meta_emitted = True
                        final_emo = ev["emotion_label"]
                        final_prof = ev["user_profile"]
                        first_tok_ms = ev["first_token_ms"]
                        prof_zh = memory_store.merge_profile(st, final_prof)
                        st.emotion_timeline.append(
                            {
                                "turn": st.turn_counter,
                                "emotion": final_emo,
                                "emotion_zh": EMOTION_ZH.get(final_emo, final_emo),
                                "valence": EMOTION_VALENCE.get(final_emo, 0.0),
                            }
                        )
                        yield _sse(
                            "meta",
                            {
                                "emotion_label": final_emo,
                                "emotion_zh": EMOTION_ZH.get(final_emo, final_emo),
                                "first_token_ms": first_tok_ms,
                                "user_profile": prof_zh,
                                "emotion_timeline": st.emotion_timeline[-20:],
                            },
                        )
                elif ev["type"] == "delta":
                    attempt_buf += ev["text"]
                    if OOC_STREAM_PAT.search(attempt_buf):
                        ooc_intercepted = True
                        break
                    if (
                        attempt == 0
                        and sent_len == 0
                        and len(attempt_buf) >= 18
                        and has_cross_turn_clone(attempt_buf, st.assistant_replies)
                    ):
                        early_clone_abort = True
                        break
                    if attempt == 0:
                        safe_end = max(sent_len, len(attempt_buf) - LOOKAHEAD)
                        if safe_end > sent_len:
                            piece = attempt_buf[sent_len:safe_end]
                            sent_len = safe_end
                            client_text += piece
                            if reply_ttft_ms is None:
                                reply_ttft_ms = round((time.perf_counter() - t_req0) * 1000.0, 1)
                            yield _sse("delta", {"text": piece})
                elif ev["type"] == "raw_done":
                    final_emo = ev["emotion_label"] or final_emo
                    final_prof = ev["user_profile"] or final_prof
                    if first_tok_ms == 0.0:
                        first_tok_ms = ev["first_token_ms"]
                    total_ms = ev["total_ms"]
                    loop_aborted = loop_aborted or ev["loop_aborted"]
                    if not (ooc_intercepted or early_clone_abort):
                        raw_clean = ev["response_text"] or dedup_response_text(attempt_buf)
                        clean_reply = strip_cross_turn_repeated_sentences(raw_clean, st.assistant_replies)

            if early_clone_abort:
                clean_reply = attempt_buf

        try:
            need_retry = False
            async for sse_msg in _run_attempt(0, base_params):
                yield sse_msg

            if not ooc_intercepted and (
                not clean_reply or has_cross_turn_clone(clean_reply, st.assistant_replies)
            ):
                need_retry = True

            if need_retry:
                retry_params = {
                    "temperature": 0.78,
                    "repetition_penalty": 1.12,
                    "frequency_penalty": 0.55,
                    "presence_penalty": 0.35,
                    "seed": int(time.time() * 1000) % 100000,
                }
                prev_clean = clean_reply
                clean_reply = ""
                ooc_intercepted = False
                async for sse_msg in _run_attempt(1, retry_params):
                    yield sse_msg
                if not clean_reply and not ooc_intercepted:
                    clean_reply = prev_clean
        except Exception as exc:
            # Roll back history if backend unavailable so user keeps control
            st.history.pop()
            st.turn_counter -= 1
            yield _sse("error", {"message": f"本地模型服务暂不可用，请检查 vLLM 是否就绪（{exc}）"})
            return

        if not meta_emitted:
            prof_zh = memory_store.merge_profile(st, final_prof)
            st.emotion_timeline.append(
                {
                    "turn": st.turn_counter,
                    "emotion": final_emo,
                    "emotion_zh": EMOTION_ZH.get(final_emo, final_emo),
                    "valence": EMOTION_VALENCE.get(final_emo, 0.0),
                }
            )
            yield _sse(
                "meta",
                {
                    "emotion_label": final_emo,
                    "emotion_zh": EMOTION_ZH.get(final_emo, final_emo),
                    "first_token_ms": first_tok_ms,
                    "user_profile": prof_zh,
                    "emotion_timeline": st.emotion_timeline[-20:],
                },
            )

        if ooc_intercepted or OOC_STREAM_PAT.search(clean_reply):
            ooc_intercepted = True
            fb_reply, fb_note = ooc_fallback_reply(user_text, st.assistant_replies)
            if client_text:
                yield _sse("replace", {"text": fb_reply})
            else:
                if reply_ttft_ms is None:
                    reply_ttft_ms = round((time.perf_counter() - t_req0) * 1000.0, 1)
                yield _sse("delta", {"text": fb_reply})
            final_reply = fb_reply
            safety_notes = [fb_note]
        else:
            candidate_reply = clean_reply.strip() or "我一直在这儿听着呢，愿意多跟我说说刚才让你心里起波澜的事吗？"
            checked_reply, safety_notes = postcheck_output(candidate_reply, safety_res)
            final_reply = dedup_response_text(checked_reply)
            if not client_text:
                if reply_ttft_ms is None:
                    reply_ttft_ms = round((time.perf_counter() - t_req0) * 1000.0, 1)
                yield _sse("delta", {"text": final_reply})
            elif final_reply.startswith(client_text):
                rem = final_reply[len(client_text) :]
                if rem:
                    if reply_ttft_ms is None:
                        reply_ttft_ms = round((time.perf_counter() - t_req0) * 1000.0, 1)
                    yield _sse("delta", {"text": rem})
            else:
                if reply_ttft_ms is None:
                    reply_ttft_ms = round((time.perf_counter() - t_req0) * 1000.0, 1)
                yield _sse("replace", {"text": final_reply})

        total_ms = round((time.perf_counter() - t_req0) * 1000.0, 1)
        if reply_ttft_ms is None:
            reply_ttft_ms = total_ms

        guards = evaluate_reply_guards(final_reply, st.assistant_replies, ooc_intercepted, loop_aborted)
        st.history.append({"turn_id": len(st.history) + 1, "role": "assistant", "content": final_reply})
        st.assistant_replies.append(final_reply)

        yield _sse(
            "done",
            {
                "response_text": final_reply,
                "emotion_label": final_emo,
                "emotion_zh": EMOTION_ZH.get(final_emo, final_emo),
                "first_token_ms": first_tok_ms,
                "reply_ttft_ms": reply_ttft_ms,
                "total_ms": total_ms,
                "safety": safety_res.to_dict(),
                "safety_notes": safety_notes,
                "guards": guards,
                "session": memory_store.snapshot(st),
            },
        )

    return StreamingResponse(event_gen(), media_type="text/event-stream")
