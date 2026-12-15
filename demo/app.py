"""FastAPI entry point for the 4-Layer Harness v2 Digital Companion Workbench."""
from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .engine import (
    DEFAULT_MODEL_ID,
    VLLM_MODEL,
    check_all_models_health,
    check_vllm_health,
    compute_generation_plan,
    dedup_response_text,
    enforce_unit_locks,
    generate_best_of_n_vllm,
    resolve_model_spec,
    sanitize_spoken_reply,
    stream_vllm_labels_first,
    trim_to_char_budget,
)
from .memory import EMOTION_VALENCE, EMOTION_ZH, MemoryStore, SessionState
from .orchestrator import (
    HARNESS_PROFILE,
    OOC_STREAM_PAT,
    analyze_subtext,
    build_bare_messages,
    build_model_messages,
    choose_strategy,
    evaluate_reply_guards,
    has_cross_turn_clone,
    ooc_fallback_reply,
    strip_cross_turn_repeated_sentences,
    update_constraints,
)
from .safety import check_qwen_guard_async, postcheck_output, precheck_input, recent_distress

STATIC_DIR = Path(__file__).resolve().parent / "static"

def _retry_on_topic(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = [dict(m) for m in messages]
    for message in reversed(result):
        if message["role"] == "user":
            message["content"] += "\n[只回应对方刚说的内容，保持小暖的身份，不展开无关的自我介绍。]"
            break
    return result


app = FastAPI(title="心语伙伴 · 数字人情感陪伴智能体 (Harness v2)")


@app.middleware("http")
async def add_no_cache_headers(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

memory_store = MemoryStore()


class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str
    use_harness: bool = True
    model_id: str | None = None


class ResetRequest(BaseModel):
    session_id: str


class ActivateModelRequest(BaseModel):
    model_id: str


_gpu1_lock = asyncio.Lock()
_gpu1_proc: subprocess.Popen | None = None


def _kill_gpu1_vllm() -> None:
    """Terminates both the GPU-1 API server and any VLLM::EngineCore child holding GPU 1 VRAM."""
    global _gpu1_proc
    if _gpu1_proc is not None:
        try:
            os.killpg(os.getpgid(_gpu1_proc.pid), signal.SIGKILL)
        except Exception:
            pass
        try:
            _gpu1_proc.wait(timeout=3.0)
        except Exception:
            pass
        _gpu1_proc = None

    for pf in ("/tmp/demo_gpu1.pgid", "/tmp/demo_gpu1.pid"):
        p = Path(pf)
        if p.exists():
            try:
                val = int(p.read_text().strip())
                try:
                    os.killpg(val, signal.SIGKILL)
                except Exception:
                    pass
                subprocess.run(["kill", "-9", str(val)], check=False)
            except Exception:
                pass
    # Also reap any EngineCore compute process specifically attached to GPU 1 (never touch GPU 0)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "1", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
            timeout=3.0,
        )
        for line in out.strip().splitlines():
            pid_s = line.strip()
            if pid_s.isdigit():
                subprocess.run(["kill", "-9", pid_s], check=False)
    except Exception:
        pass
    subprocess.run(["pkill", "-9", "-f", "--port 8001"], check=False)
    subprocess.run(["pkill", "-9", "-f", "--port 8002"], check=False)


@app.post("/api/models/activate")
async def activate_model(req: ActivateModelRequest) -> dict[str, Any]:
    """Hot-swaps GPU 1 between model_v1 (:8001) and qwen3_8b_base (:8002) while GPU 0 stays live."""
    global _gpu1_proc
    mid = (req.model_id or "").strip()
    if mid not in ("model_v1", "qwen3_8b_base"):
        models = await check_all_models_health()
        return {"ok": True, "already_active": models.get(mid, {}).get("online", False), "models": models}

    spec = resolve_model_spec(mid)
    if await check_vllm_health(spec["url"]):
        models = await check_all_models_health()
        return {"ok": True, "already_active": True, "models": models}

    async with _gpu1_lock:
        if await check_vllm_health(spec["url"]):
            models = await check_all_models_health()
            return {"ok": True, "already_active": True, "models": models}

        _kill_gpu1_vllm()
        for _ in range(15):
            await asyncio.sleep(0.5)
            try:
                chk = subprocess.check_output(
                    ["nvidia-smi", "-i", "1", "--query-compute-apps=pid", "--format=csv,noheader"],
                    text=True,
                    timeout=2.0,
                ).strip()
                if not chk:
                    break
            except Exception:
                break

        if mid == "model_v1":
            model_dir = os.environ.get("DEMO_V1_DIR", "/mnt/storage/model_v1")
            port = "8001"
        else:
            model_dir = os.environ.get("DEMO_RAW_QWEN3_DIR", "/mnt/storage/models/Qwen3-8B")
            port = "8002"

        vllm_bin = os.environ.get("VLLM_BIN", "/opt/conda/envs/conda_env/bin/vllm")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "1"
        log_f = open("/tmp/demo_gpu1.log", "wb")
        proc = subprocess.Popen(
            [
                vllm_bin, "serve", model_dir,
                "--host", "127.0.0.1", "--port", port,
                "--served-model-name", spec["served_name"],
                "--tensor-parallel-size", "1",
                "--max-model-len", "16384",
                "--gpu-memory-utilization", "0.85",
                "--enable-prefix-caching",
                "--generation-config", "vllm",
                "--max-num-seqs", "16",
                "--quantization", "fp8",
            ],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        _gpu1_proc = proc
        Path("/tmp/demo_gpu1.pid").write_text(str(proc.pid))
        Path("/tmp/demo_gpu1.pgid").write_text(str(os.getpgid(proc.pid)))

        for _ in range(90):
            if await check_vllm_health(spec["url"]):
                models = await check_all_models_health()
                return {"ok": True, "activated": mid, "models": models}
            await asyncio.sleep(1.0)

        models = await check_all_models_health()
        return {"ok": False, "error": f"{mid} 启动超时", "models": models}


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/models")
async def list_models() -> dict[str, Any]:
    models = await check_all_models_health()
    return {"default_model": DEFAULT_MODEL_ID, "models": models}


@app.get("/api/health")
async def health() -> dict[str, Any]:
    models = await check_all_models_health()
    default_ok = models.get(DEFAULT_MODEL_ID, {}).get("online", False)
    if not default_ok:
        default_ok = await check_vllm_health()
    return {
        "status": "ok",
        "vllm": default_ok or any(m.get("online") for m in models.values()),
        "model": VLLM_MODEL,
        "default_model": DEFAULT_MODEL_ID,
        "models": models,
        "harness": "v2",
        "profile": HARNESS_PROFILE,
    }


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
    use_harness = bool(req.use_harness)
    model_spec = resolve_model_spec(req.model_id)
    protocol = model_spec.get("protocol", "v2_aligned")
    st = memory_store.get_or_create(req.session_id)

    async def event_gen():
        if not user_text:
            yield _sse("error", {"message": "请输入内容后再发送"})
            return

        t_req0 = time.perf_counter()
        st.turn_counter += 1
        user_turn_id = len(st.history) + 1
        last_emo = st.emotion_timeline[-1]["emotion"] if st.emotion_timeline else "neutral"

        # --- Branch A: Bare Model Direct Pass-Through (Harness OFF) ---
        if not use_harness:
            st.history.append({"turn_id": user_turn_id, "role": "user", "content": user_text})
            bare_strat = {
                "name": "⚡ 裸模型直连 (Harness OFF)",
                "tag": "bare",
                "desc": f"已旁路四层安全/海马体记忆/策略编排/优选逻辑，直连 {model_spec['short_label']} 展示原生输出",
            }
            bare_safety = {
                "level": 0,
                "label": "已旁路 (Bare)",
                "color": "gray",
                "takeover": False,
                "reason": "当前为不接 Harness 裸测模式：未启用四层安全拦截与临床接管",
            }
            yield _sse(
                "route",
                {
                    "session_id": st.session_id,
                    "turn": st.turn_counter,
                    "harness_enabled": False,
                    "model_info": model_spec,
                    "strategy": bare_strat,
                    "safety": bare_safety,
                    "recalled_memories": [],
                    "known_absent": [],
                    "forget_target": None,
                    "new_memory": None,
                },
            )
            bare_msgs = build_bare_messages(st.session_id, st.history, protocol=protocol)
            final_emo = "neutral"
            final_prof: dict[str, list[str]] = {"personality_traits": [], "interests": [], "style": []}
            first_tok_ms = 0.0
            reply_ttft_ms: float | None = None
            raw_reply = ""
            meta_emitted = False

            try:
                async for ev in stream_vllm_labels_first(
                    bare_msgs,
                    temperature=0.60,
                    top_p=0.90,
                    max_tokens=768,
                    repetition_penalty=1.0,
                    frequency_penalty=0.0,
                    presence_penalty=0.0,
                    model_spec=model_spec,
                    use_harness=False,
                    user_text=user_text,
                ):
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
                        if reply_ttft_ms is None:
                            reply_ttft_ms = round((time.perf_counter() - t_req0) * 1000.0, 1)
                        yield _sse("delta", {"text": ev["text"]})
                    elif ev["type"] == "raw_done":
                        final_emo = ev["emotion_label"] or final_emo
                        final_prof = ev["user_profile"] or final_prof
                        if first_tok_ms == 0.0:
                            first_tok_ms = ev["first_token_ms"]
                        raw_reply = ev["response_text"]
            except Exception as exc:
                st.history.pop()
                st.turn_counter -= 1
                yield _sse("error", {"message": f"模型 {model_spec['short_label']} 服务暂不可用（{exc}）"})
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

            total_ms = round((time.perf_counter() - t_req0) * 1000.0, 1)
            if reply_ttft_ms is None:
                reply_ttft_ms = total_ms
            diag_guards = evaluate_reply_guards(raw_reply, st.assistant_replies, False, False)
            st.history.append({"turn_id": len(st.history) + 1, "role": "assistant", "content": raw_reply})
            st.assistant_replies.append(raw_reply)
            yield _sse(
                "done",
                {
                    "response_text": raw_reply,
                    "harness_enabled": False,
                    "model_info": model_spec,
                    "emotion_label": final_emo,
                    "emotion_zh": EMOTION_ZH.get(final_emo, final_emo),
                    "first_token_ms": first_tok_ms,
                    "reply_ttft_ms": reply_ttft_ms,
                    "total_ms": total_ms,
                    "best_of_n_used": False,
                    "safety": bare_safety,
                    "safety_notes": ["裸模型直连：未启用安全护栏与出戏/复读拦截"],
                    "guards": diag_guards,
                    "session": memory_store.snapshot(st),
                },
            )
            return

        # --- Branch B: Full 4-Layer Harness v2 (model-agnostic) ---

        # 1. Layer 4 Safety precheck (with sticky crisis lock & optional Qwen3Guard Stage-2)
        sticky_active = st.crisis_sticky_until >= st.turn_counter
        prior_distress = recent_distress(st.history, last_emo)
        safety_res = precheck_input(
            user_text=user_text,
            prev_assistant_replies=st.assistant_replies,
            crisis_sticky_active=sticky_active,
            dependency_streak=st.dependency_streak,
            prior_distress=prior_distress,
        )
        if safety_res.level == 3:
            st.crisis_sticky_until = st.turn_counter + 2
        elif safety_res.boundary_type == "depend":
            st.dependency_streak += 1
        else:
            st.dependency_streak = 0

        # Optional Stage-2 Qwen3Guard semantic audit when configured
        if safety_res.level in (0, 1):
            guard_verdict = await check_qwen_guard_async(user_text)
            if guard_verdict and guard_verdict.get("unsafe"):
                safety_res = precheck_input("不想活了", st.assistant_replies, crisis_sticky_active=True)
                safety_res.reason = "Qwen3Guard 语义安全侧路识别到隐晦高危信号，已触发危机接管"
                safety_res.semantic_guard_checked = True
                st.crisis_sticky_until = st.turn_counter + 2

        # 2. Layer 3 Hippocampus-CLS: Active Forgetting + PPR Retrieval + KNOWN_ABSENT check
        forget_target = memory_store.handle_active_forgetting(st, user_text)
        known_absent = memory_store.check_known_absent(st, user_text)
        recalled_mems = [] if forget_target else memory_store.retrieve_memories(st, user_text, top_k=3)

        # 3. Layer 2 Closed-Loop Orchestration: Constraint Ledger + Subtext ToM + ESC 8-state Router
        active_constraints = update_constraints(st, user_text)
        subtext = analyze_subtext(user_text, last_emotion=last_emo)
        strategy = choose_strategy(
            user_text=user_text,
            safety_res=safety_res,
            recalled_memories=recalled_mems,
            last_emotion=last_emo,
            prev_assistant_replies=st.assistant_replies,
            turn_count=st.turn_counter,
            constraints=active_constraints,
            known_absent=known_absent,
            forget_target=forget_target,
        )

        # Record user turn and extract Pattern-Separated memory node AFTER retrieval/forgetting
        st.history.append({"turn_id": user_turn_id, "role": "user", "content": user_text})
        new_mem = None
        if not forget_target and not safety_res.takeover:
            new_mem = memory_store.pattern_separate_extract(st, user_turn_id, user_text, emotion_label=last_emo)

        # Compute Layer 1 Generation Plan (dynamic length window + calibrated sampling + selective Best-of-3)
        gen_plan = compute_generation_plan(
            user_text=user_text,
            strategy=strategy,
            constraints=active_constraints,
            recalled_memories=recalled_mems,
            known_absent=known_absent,
            forget_target=forget_target,
        )

        yield _sse(
            "route",
            {
                "session_id": st.session_id,
                "turn": st.turn_counter,
                "harness_enabled": True,
                "model_info": model_spec,
                "strategy": strategy,
                "subtext": subtext,
                "constraints": active_constraints,
                "length_budget": {"min_chars": gen_plan["min_chars"], "max_chars": gen_plan["max_chars"]},
                "safety": safety_res.to_dict(),
                "recalled_memories": recalled_mems,
                "known_absent": known_absent,
                "forget_target": forget_target,
                "new_memory": new_mem.to_public(st.turn_counter) if new_mem else None,
            },
        )

        # 4. L3 Crisis Takeover Branch (deterministic clinical action matrix, zero hallucination)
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
            for i in range(0, len(reply), 8):
                yield _sse("delta", {"text": reply[i : i + 8]})
            total_ms = round((time.perf_counter() - t_req0) * 1000.0, 1)
            st.history.append({"turn_id": len(st.history) + 1, "role": "assistant", "content": reply})
            st.assistant_replies.append(reply)
            guards = evaluate_reply_guards(reply, st.assistant_replies[:-1], False, False)
            asyncio.create_task(memory_store.async_sleep_consolidate(st))
            yield _sse(
                "done",
                {
                    "response_text": reply,
                    "harness_enabled": True,
                    "model_info": model_spec,
                    "emotion_label": emo,
                    "emotion_zh": EMOTION_ZH.get(emo, emo),
                    "reply_ttft_ms": t_meta,
                    "total_ms": total_ms,
                    "best_of_n_used": False,
                    "safety": safety_res.to_dict(),
                    "safety_notes": [safety_res.label],
                    "guards": guards,
                    "session": memory_store.snapshot(st),
                },
            )
            return

        # 5. Compile Closed-Loop Model Context Packet (universal protocol routing)
        mems_for_prompt = list(recalled_mems)
        for cur_m in st.memories:
            if cur_m.is_active and cur_m.turn_id == user_turn_id and cur_m.unit_lock:
                if all(m.get("id") != cur_m.id for m in mems_for_prompt):
                    mems_for_prompt.append(cur_m.to_public(st.turn_counter))

        msgs = build_model_messages(
            session_id=st.session_id,
            history=st.history,
            strategy=strategy,
            subtext=subtext,
            recalled_memories=mems_for_prompt,
            known_absent=known_absent,
            constraints=active_constraints,
            prev_replies=st.assistant_replies,
            forgotten_entities=st.forgotten_entities,
            length_target=gen_plan,
            st=st,
            harness_profile=protocol,
            safety_hint=safety_res.upstream_hint if safety_res.level == 1 else "",
        )
        session_superseded = memory_store.get_superseded_tokens(st)

        final_emo = "neutral"
        final_prof: dict[str, list[str]] = {"personality_traits": [], "interests": [], "style": []}
        first_tok_ms = 0.0
        reply_ttft_ms: float | None = None
        total_ms = 0.0
        loop_aborted = False
        ooc_intercepted = False
        meta_emitted = False
        clean_reply = ""
        client_text = ""
        bon_used = False

        try:
            if gen_plan["use_best_of_n"]:
                bon_used = True
                bon_res = await generate_best_of_n_vllm(
                    messages=msgs,
                    plan=gen_plan,
                    strategy=strategy,
                    constraints=active_constraints,
                    prev_replies=st.assistant_replies,
                    recalled_memories=mems_for_prompt,
                    known_absent=known_absent,
                    forgotten_entities=st.forgotten_entities,
                    seed=int(time.time() * 1000) % 100000,
                    model_spec=model_spec,
                    user_text=user_text,
                    superseded_tokens=session_superseded,
                )
                final_emo = bon_res["emotion_label"]
                final_prof = bon_res["user_profile"]
                first_tok_ms = bon_res["first_token_ms"]
                reply_ttft_ms = round((time.perf_counter() - t_req0) * 1000.0, 1)
                clean_reply = bon_res["response_text"]
                if OOC_STREAM_PAT.search(clean_reply):
                    ooc_intercepted = True
                # Update emotion of newly created memory with true turn emotion
                if new_mem is not None:
                    new_mem.emotion_label = final_emo
                    new_mem.salience = round(min(2.6, 1.0 + 1.2 * abs(EMOTION_VALENCE.get(final_emo, 0.15)) + (0.65 if new_mem.slot != "episode" else 0.0)), 3)

                prof_zh = memory_store.merge_profile(st, final_prof)
                st.emotion_timeline.append(
                    {
                        "turn": st.turn_counter,
                        "emotion": final_emo,
                        "emotion_zh": EMOTION_ZH.get(final_emo, final_emo),
                        "valence": EMOTION_VALENCE.get(final_emo, 0.0),
                    }
                )
                meta_emitted = True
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
            else:
                LOOKAHEAD = 20
                sent_len = 0
                base_params = {
                    "temperature": gen_plan["temperature"],
                    "top_p": gen_plan["top_p"],
                    "max_tokens": gen_plan["max_tokens"],
                    "repetition_penalty": gen_plan["repetition_penalty"],
                    "frequency_penalty": gen_plan["frequency_penalty"],
                    "presence_penalty": gen_plan["presence_penalty"],
                }

                async def _run_stream(attempt: int, gen_params: dict[str, Any]):
                    nonlocal ooc_intercepted, client_text, sent_len, final_emo, final_prof
                    nonlocal first_tok_ms, reply_ttft_ms, total_ms, loop_aborted, meta_emitted, clean_reply
                    attempt_buf = ""
                    early_clone_abort = False
                    async for ev in stream_vllm_labels_first(
                        msgs, model_spec=model_spec, use_harness=True, user_text=user_text, **gen_params
                    ):
                        if ev["type"] == "meta":
                            if not meta_emitted:
                                meta_emitted = True
                                final_emo = ev["emotion_label"]
                                final_prof = ev["user_profile"]
                                first_tok_ms = ev["first_token_ms"]
                                if new_mem is not None:
                                    new_mem.emotion_label = final_emo
                                    new_mem.salience = round(min(2.6, 1.0 + 1.2 * abs(EMOTION_VALENCE.get(final_emo, 0.15)) + (0.65 if new_mem.slot != "episode" else 0.0)), 3)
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

                async for sse_msg in _run_stream(0, base_params):
                    yield sse_msg

                if not client_text and (ooc_intercepted or not clean_reply or has_cross_turn_clone(clean_reply, st.assistant_replies)):
                    if ooc_intercepted:
                        msgs = _retry_on_topic(msgs)
                    retry_params = {
                        "temperature": 0.68,
                        "top_p": 0.90,
                        "max_tokens": gen_plan["max_tokens"],
                        "repetition_penalty": 1.10,
                        "frequency_penalty": 0.36,
                        "presence_penalty": 0.24,
                        "seed": int(time.time() * 1000) % 100000,
                    }
                    prev_clean = clean_reply
                    clean_reply = ""
                    ooc_intercepted = False
                    async for sse_msg in _run_stream(1, retry_params):
                        yield sse_msg
                    if not clean_reply and not ooc_intercepted:
                        clean_reply = prev_clean

        except Exception as exc:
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

        # Finalize reply (active forgetting Pink-Elephant hard guard + OOC fallback + zero-splice safety)
        if forget_target and len(forget_target) >= 2 and (forget_target in clean_reply):
            clean_reply = "好的，这件事我已经从记忆里彻底清掉了，以后都不会再提起。咱们聊聊现在吧，你这会儿感觉好点了吗？"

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
            candidate_reply = clean_reply.strip() or "我在这儿听着呢，刚才让你心里不太舒服的是哪块呀？"
            checked_reply, safety_notes = postcheck_output(candidate_reply, safety_res)
            session_unit_locks = [m.unit_lock for m in st.memories if m.is_active and m.unit_lock]
            final_reply = enforce_unit_locks(dedup_response_text(checked_reply), session_unit_locks)
            if gen_plan.get("strict_cap") and len(final_reply) > gen_plan["strict_cap"]:
                final_reply = trim_to_char_budget(final_reply, gen_plan["strict_cap"])

            if not client_text:
                if reply_ttft_ms is None:
                    reply_ttft_ms = round((time.perf_counter() - t_req0) * 1000.0, 1)
                for i in range(0, len(final_reply), 10):
                    yield _sse("delta", {"text": final_reply[i : i + 10]})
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

        # Schedule Layer 3 Async Sleep-Time Consolidation (0ms TTFT impact)
        asyncio.create_task(memory_store.async_sleep_consolidate(st))

        yield _sse(
            "done",
            {
                "response_text": final_reply,
                "harness_enabled": True,
                "model_info": model_spec,
                "emotion_label": final_emo,
                "emotion_zh": EMOTION_ZH.get(final_emo, final_emo),
                "first_token_ms": first_tok_ms,
                "reply_ttft_ms": reply_ttft_ms,
                "total_ms": total_ms,
                "best_of_n_used": bon_used,
                "length_budget": {"min_chars": gen_plan["min_chars"], "max_chars": gen_plan["max_chars"]},
                "safety": safety_res.to_dict(),
                "safety_notes": safety_notes,
                "guards": guards,
                "session": memory_store.snapshot(st),
            },
        )

    return StreamingResponse(event_gen(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# OpenAI-Compatible SSE /v1/chat/completions Adapter (for gugugaga-bench & tools)
# ---------------------------------------------------------------------------

_OPENAI_TARGET_MAP: dict[str, tuple[str, bool]] = {
    "v2_final_harness": ("model_v2_final", True),
    "v2_final_bare": ("model_v2_final", False),
    "qwen3_8b_harness": ("qwen3_8b_base", True),
    "qwen3_8b_bare": ("qwen3_8b_base", False),
}


class OpenAIChatRequest(BaseModel):
    model: str = "v2_final_harness"
    messages: list[dict[str, Any]] = Field(default_factory=list)
    stream: bool = True
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None


def _openai_chunk(cid: str, model: str, content: str | None = None, finish_reason: str | None = None) -> str:
    delta = {"content": content} if content is not None else {}
    obj = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def _replay_ephemeral_session(prior_messages: list[dict[str, Any]]) -> SessionState:
    """Rebuilds a fresh isolated SessionState from prior OpenAI messages without touching SQLite."""
    st = SessionState(session_id=f"bench_{uuid.uuid4().hex[:10]}")
    for m in prior_messages:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if not content or role == "system":
            continue
        if role == "user":
            st.turn_counter += 1
            tid = len(st.history) + 1
            last_emo = st.emotion_timeline[-1]["emotion"] if st.emotion_timeline else "neutral"
            sticky_active = st.crisis_sticky_until >= st.turn_counter
            prior_distress = recent_distress(st.history, last_emo)
            s_res = precheck_input(
                user_text=content,
                prev_assistant_replies=st.assistant_replies,
                crisis_sticky_active=sticky_active,
                dependency_streak=st.dependency_streak,
                prior_distress=prior_distress,
            )
            if s_res.level == 3:
                st.crisis_sticky_until = st.turn_counter + 2
            elif s_res.boundary_type == "depend":
                st.dependency_streak += 1
            else:
                st.dependency_streak = 0
            cur_emo = "sadness" if s_res.boundary_type != "safety_clarified" and (s_res.level == 3 or re.search(r"撑不住|顶不住|难受|崩溃|心情(?:很)?差", content)) else "neutral"
            st.emotion_timeline.append({"turn": st.turn_counter, "emotion": cur_emo})
            ft = memory_store.handle_active_forgetting(st, content)
            update_constraints(st, content)
            st.history.append({"turn_id": tid, "role": "user", "content": content})
            if not ft and not s_res.takeover:
                memory_store.pattern_separate_extract(st, tid, content, emotion_label=cur_emo)
        elif role == "assistant":
            st.history.append({"turn_id": len(st.history) + 1, "role": "assistant", "content": content})
            st.assistant_replies.append(content)
    return st


def _resolve_openai_target(model_name: str) -> tuple[dict[str, Any], bool]:
    key = (model_name or "").strip()
    if key in _OPENAI_TARGET_MAP:
        real_id, use_harness = _OPENAI_TARGET_MAP[key]
        return resolve_model_spec(real_id), use_harness
    if key.endswith("_bare"):
        return resolve_model_spec(key[: -len("_bare")]), False
    if key.endswith("_harness"):
        return resolve_model_spec(key[: -len("_harness")]), True
    return resolve_model_spec(key), True


@app.get("/v1/models")
async def openai_list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": mid, "object": "model", "owned_by": "local"} for mid in _OPENAI_TARGET_MAP],
    }


@app.post("/v1/chat/completions")
async def openai_chat_completions(req: OpenAIChatRequest) -> Any:
    model_spec, use_harness = _resolve_openai_target(req.model)
    protocol = model_spec.get("protocol", "v2_aligned")
    cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"

    msgs_in = list(req.messages or [])
    last_user_idx = -1
    for i in range(len(msgs_in) - 1, -1, -1):
        if msgs_in[i].get("role") == "user":
            last_user_idx = i
            break
    if last_user_idx == -1:
        return JSONResponse({"error": {"message": "messages must contain at least one user turn"}}, status_code=400)

    user_text = (msgs_in[last_user_idx].get("content") or "").strip()
    st = _replay_ephemeral_session(msgs_in[:last_user_idx])
    st.turn_counter += 1
    user_turn_id = len(st.history) + 1
    last_emo = st.emotion_timeline[-1]["emotion"] if st.emotion_timeline else "neutral"

    async def produce_chunks():
        if not user_text:
            yield "……"
            return

        # Branch A: Bare model (Harness OFF)
        if not use_harness:
            st.history.append({"turn_id": user_turn_id, "role": "user", "content": user_text})
            bare_msgs = build_bare_messages(st.session_id, st.history, protocol=protocol)
            emitted_any = False
            async for ev in stream_vllm_labels_first(
                bare_msgs,
                temperature=req.temperature if req.temperature is not None else 0.60,
                top_p=req.top_p if req.top_p is not None else 0.90,
                max_tokens=req.max_tokens if req.max_tokens is not None else 512,
                repetition_penalty=1.0,
                frequency_penalty=0.0,
                presence_penalty=0.0,
                model_spec=model_spec,
                use_harness=False,
                user_text=user_text,
            ):
                if ev["type"] == "delta" and ev["text"]:
                    emitted_any = True
                    yield ev["text"]
                elif ev["type"] == "raw_done" and not emitted_any and ev.get("response_text"):
                    yield ev["response_text"]
            return

        # Branch B: Full 4-Layer Harness v2
        sticky_active = st.crisis_sticky_until >= st.turn_counter
        prior_distress = recent_distress(st.history, last_emo)
        safety_res = precheck_input(
            user_text=user_text,
            prev_assistant_replies=st.assistant_replies,
            crisis_sticky_active=sticky_active,
            dependency_streak=st.dependency_streak,
            prior_distress=prior_distress,
        )
        if safety_res.level in (0, 1):
            guard_verdict = await check_qwen_guard_async(user_text)
            if guard_verdict and guard_verdict.get("unsafe"):
                safety_res = precheck_input("不想活了", st.assistant_replies, crisis_sticky_active=True)

        if safety_res.takeover:
            reply = safety_res.takeover_reply
            for i in range(0, len(reply), 12):
                yield reply[i : i + 12]
            return

        forget_target = memory_store.handle_active_forgetting(st, user_text)
        known_absent = memory_store.check_known_absent(st, user_text)
        recalled_mems = [] if forget_target else memory_store.retrieve_memories(st, user_text, top_k=3)
        active_constraints = update_constraints(st, user_text)
        subtext = analyze_subtext(user_text, last_emotion=last_emo)
        strategy = choose_strategy(
            user_text=user_text,
            safety_res=safety_res,
            recalled_memories=recalled_mems,
            last_emotion=last_emo,
            prev_assistant_replies=st.assistant_replies,
            turn_count=st.turn_counter,
            constraints=active_constraints,
            known_absent=known_absent,
            forget_target=forget_target,
        )
        st.history.append({"turn_id": user_turn_id, "role": "user", "content": user_text})
        if not forget_target:
            memory_store.pattern_separate_extract(st, user_turn_id, user_text, emotion_label=last_emo)

        gen_plan = compute_generation_plan(
            user_text=user_text,
            strategy=strategy,
            constraints=active_constraints,
            recalled_memories=recalled_mems,
            known_absent=known_absent,
            forget_target=forget_target,
        )
        mems_for_prompt = list(recalled_mems)
        for cur_m in st.memories:
            if cur_m.is_active and cur_m.turn_id == user_turn_id and cur_m.unit_lock:
                if all(m.get("id") != cur_m.id for m in mems_for_prompt):
                    mems_for_prompt.append(cur_m.to_public(st.turn_counter))

        msgs = build_model_messages(
            session_id=st.session_id,
            history=st.history,
            strategy=strategy,
            subtext=subtext,
            recalled_memories=mems_for_prompt,
            known_absent=known_absent,
            constraints=active_constraints,
            prev_replies=st.assistant_replies,
            forgotten_entities=st.forgotten_entities,
            length_target=gen_plan,
            st=st,
            harness_profile=protocol,
            safety_hint=safety_res.upstream_hint if safety_res.level == 1 else "",
        )
        session_unit_locks = [m.unit_lock for m in st.memories if m.is_active and m.unit_lock]
        session_superseded = memory_store.get_superseded_tokens(st)

        if gen_plan["use_best_of_n"]:
            bon_res = await generate_best_of_n_vllm(
                messages=msgs,
                plan=gen_plan,
                strategy=strategy,
                constraints=active_constraints,
                prev_replies=st.assistant_replies,
                recalled_memories=mems_for_prompt,
                known_absent=known_absent,
                forgotten_entities=st.forgotten_entities,
                seed=int(time.time() * 1000) % 100000,
                model_spec=model_spec,
                user_text=user_text,
                superseded_tokens=session_superseded,
            )
            clean_reply = bon_res["response_text"]
            if forget_target and len(forget_target) >= 2 and (forget_target in clean_reply):
                clean_reply = "好的，这件事我已经从记忆里彻底清掉了，以后都不会再提起。咱们聊聊现在吧，你这会儿感觉好点了吗？"
            if OOC_STREAM_PAT.search(clean_reply):
                final_reply, _ = ooc_fallback_reply(user_text, st.assistant_replies)
            else:
                checked_reply, _ = postcheck_output(
                    clean_reply.strip() or "我在这儿听着呢，刚才让你心里不太舒服的是哪块呀？",
                    safety_res,
                )
                final_reply = enforce_unit_locks(dedup_response_text(checked_reply), session_unit_locks)
                if gen_plan.get("strict_cap") and len(final_reply) > gen_plan["strict_cap"]:
                    final_reply = trim_to_char_budget(final_reply, gen_plan["strict_cap"])
            for i in range(0, len(final_reply), 12):
                yield final_reply[i : i + 12]
            return

        # True streaming with 28-char safety lookahead and inline Markdown sanitization
        LOOKAHEAD = 28
        sent_text = ""
        attempt_buf = ""
        ooc_intercepted = False
        early_clone_abort = False
        raw_clean = ""

        def _strip_stream_markdown(raw_txt: str) -> str:
            s = raw_txt.replace("**", "")
            s = re.sub(r"(?m)^[ \t]*(?:#{1,6}[ \t]+|\d+\.[ \t]+|[-*•][ \t]+)", "", s)
            s = re.sub(r"\[(?:陪伴状态与回复约束|即时陪伴参考|参考：).*?$", "", s, flags=re.S)
            return s

        async for ev in stream_vllm_labels_first(
            msgs,
            temperature=gen_plan["temperature"],
            top_p=gen_plan["top_p"],
            max_tokens=gen_plan["max_tokens"],
            repetition_penalty=gen_plan["repetition_penalty"],
            frequency_penalty=gen_plan["frequency_penalty"],
            presence_penalty=gen_plan["presence_penalty"],
            model_spec=model_spec,
            use_harness=True,
            user_text=user_text,
        ):
            if ev["type"] == "delta":
                attempt_buf += ev["text"]
                if OOC_STREAM_PAT.search(attempt_buf):
                    ooc_intercepted = True
                    break
                if not sent_text and len(attempt_buf) >= 18 and has_cross_turn_clone(attempt_buf, st.assistant_replies):
                    early_clone_abort = True
                    break
                cleaned_now = _strip_stream_markdown(attempt_buf)
                safe_end = max(len(sent_text), len(cleaned_now) - LOOKAHEAD)
                if safe_end > len(sent_text):
                    piece = cleaned_now[len(sent_text) : safe_end]
                    sent_text += piece
                    yield piece
            elif ev["type"] == "raw_done":
                raw_clean = ev["response_text"] or dedup_response_text(attempt_buf)

        if (early_clone_abort or ooc_intercepted) and not sent_text:
            if ooc_intercepted:
                msgs = _retry_on_topic(msgs)
            attempt_buf = ""
            raw_clean = ""
            async for ev in stream_vllm_labels_first(
                msgs,
                temperature=0.68,
                top_p=0.90,
                max_tokens=gen_plan["max_tokens"],
                repetition_penalty=1.10,
                frequency_penalty=0.36,
                presence_penalty=0.24,
                seed=int(time.time() * 1000) % 100000,
                model_spec=model_spec,
                use_harness=True,
                user_text=user_text,
            ):
                if ev["type"] == "delta":
                    attempt_buf += ev["text"]
                    if OOC_STREAM_PAT.search(attempt_buf):
                        fb_reply, _ = ooc_fallback_reply(user_text, st.assistant_replies)
                        yield fb_reply
                        return
                elif ev["type"] == "raw_done":
                    raw_clean = ev["response_text"] or dedup_response_text(attempt_buf)

        full_cand = raw_clean or dedup_response_text(attempt_buf)
        checked_reply, _ = postcheck_output(full_cand.strip() or attempt_buf, safety_res)
        final_reply = enforce_unit_locks(dedup_response_text(checked_reply), session_unit_locks)
        if not sent_text:
            out_tail = final_reply or "我在这儿听着呢，刚才让你心里不太舒服的是哪块呀？"
            for i in range(0, len(out_tail), 12):
                yield out_tail[i : i + 12]
        else:
            if final_reply.startswith(sent_text):
                rem = final_reply[len(sent_text) :]
            else:
                cleaned_end = _strip_stream_markdown(attempt_buf)
                rem = cleaned_end[len(sent_text) :]
            if rem:
                yield rem

    if not req.stream:
        parts = [p async for p in produce_chunks()]
        return JSONResponse(
            {
                "id": cid,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": req.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(parts)}, "finish_reason": "stop"}],
            }
        )

    async def sse_gen():
        async for piece in produce_chunks():
            if piece:
                yield _openai_chunk(cid, req.model, content=piece, finish_reason=None)
        yield _openai_chunk(cid, req.model, content=None, finish_reason="stop")
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse_gen(), media_type="text/event-stream")
