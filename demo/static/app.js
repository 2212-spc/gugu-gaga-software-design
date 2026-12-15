(() => {
  try {
    localStorage.removeItem("companion_demo_sid_v1");
  } catch {}
  function newSessionId() {
    return "sess_" + Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 8);
  }
  let sessionId = newSessionId();

  const $ = (id) => document.getElementById(id);
  const chatMessages = $("chatMessages");
  const chatInput = $("chatInput");
  const chatForm = $("chatForm");
  const btnSend = $("btnSend");
  const btnReset = $("btnReset");
  const btnTts = $("btnTts");
  const btnToggleCockpit = $("btnToggleCockpit");
  const modelSelect = $("modelSelect");
  const btnHarnessOn = $("btnHarnessOn");
  const btnHarnessOff = $("btnHarnessOff");
  const cockpitPane = $("cockpitPane");
  const avatarPanel = $("avatarPanel");
  const eyesGroup = $("eyesGroup");
  const eyesClosed = $("eyesClosed");
  const mouthClosed = $("mouthClosed");
  const mouthOpen = $("mouthOpen");
  const browL = $("browL");
  const browR = $("browR");
  const blushL = $("blushL");
  const blushR = $("blushR");
  const avatarMoodPill = $("avatarMoodPill");

  let ttsEnabled = false;
  let sending = false;
  let lipTimer = null;
  let currentModelId = localStorage.getItem("companion_model_id") || "model_v2_final";
  let useHarness = localStorage.getItem("companion_use_harness") !== "false";
  let modelsCatalog = {};

  $("sessionLabel").textContent = "会话: " + sessionId;
  if (modelSelect) modelSelect.value = currentModelId;

  function syncModeUI() {
    if (btnHarnessOn) btnHarnessOn.classList.toggle("active", useHarness);
    if (btnHarnessOff) btnHarnessOff.classList.toggle("active", !useHarness);
    if (cockpitPane) cockpitPane.classList.toggle("bare-mode", !useHarness);
    const info = modelsCatalog[currentModelId];
    const mShort = info ? info.short_label : currentModelId;
    if ($("engineModelSub")) {
      $("engineModelSub").textContent = useHarness
        ? `${mShort} · 四层 Harness ON`
        : `${mShort} · 裸模型直连 (Harness OFF)`;
    }
    const badge = $("statusBadge");
    const st = $("statusText");
    if (info && !info.online && st) {
      badge.classList.add("warn");
      st.textContent = `${mShort} 离线中 (请检查后端)`;
    } else if (info && info.online && st) {
      badge.classList.remove("warn");
      st.textContent = `100% 本地离线 (${mShort} · ${useHarness ? "🛡️ Harness ON" : "⚡ 裸测 OFF"})`;
    }
  }

  // 1. Health check & Models catalog
  async function checkHealth() {
    try {
      const r = await fetch("/api/health");
      const d = await r.json();
      if (d.models) {
        modelsCatalog = d.models;
        if (modelSelect) {
          Array.from(modelSelect.options).forEach((opt) => {
            const m = modelsCatalog[opt.value];
            if (m) {
              opt.textContent = `${m.label} ${m.online ? "[在线]" : "[未启动]"}`;
            }
          });
        }
      }
      const badge = $("statusBadge");
      const st = $("statusText");
      const selInfo = modelsCatalog[currentModelId];
      const selOk = selInfo ? selInfo.online : d.vllm;
      if (selOk) {
        badge.classList.remove("warn");
        const mShort = selInfo ? selInfo.short_label : d.model;
        st.textContent = `100% 本地离线 (${mShort} · ${useHarness ? "🛡️ Harness ON" : "⚡ 裸测 OFF"})`;
      } else {
        badge.classList.add("warn");
        st.textContent = selInfo ? `${selInfo.short_label} 未启动，可切换其它在线模型` : "等待本地 vLLM 引擎就绪...";
      }
      syncModeUI();
    } catch {
      $("statusBadge").classList.add("warn");
      $("statusText").textContent = "后端连接异常";
    }
  }
  syncModeUI();
  checkHealth();
  setInterval(checkHealth, 12000);

  // 2. Blinking + Lip-Sync + 16-Emotion Expressions
  function triggerBlink() {
    eyesGroup.classList.add("hidden");
    eyesClosed.classList.remove("hidden");
    setTimeout(() => {
      eyesClosed.classList.add("hidden");
      eyesGroup.classList.remove("hidden");
    }, 140);
    setTimeout(triggerBlink, 3200 + Math.random() * 2600);
  }
  setTimeout(triggerBlink, 2000);

  function setSpeaking(active) {
    if (active) {
      avatarPanel.classList.add("speaking");
      if (!lipTimer) {
        let open = false;
        lipTimer = setInterval(() => {
          open = !open;
          mouthClosed.classList.toggle("hidden", open);
          mouthOpen.classList.toggle("hidden", !open);
        }, 140);
      }
    } else {
      avatarPanel.classList.remove("speaking");
      if (lipTimer) {
        clearInterval(lipTimer);
        lipTimer = null;
      }
      mouthOpen.classList.add("hidden");
      mouthClosed.classList.remove("hidden");
    }
  }

  function applyEmotionExpression(emo, emoZh) {
    avatarPanel.setAttribute("data-emotion", emo || "neutral");
    avatarMoodPill.textContent = "情绪感知：" + (emoZh || "平和中性");

    // Default neutral brows & smile
    let bL = "M100,113 Q113,108 126,113";
    let bR = "M154,113 Q167,108 180,113";
    let m = "M130,167 Q140,174 150,167";
    let blush = "0.32";

    if (["joy", "pride", "gratitude", "relaxed"].includes(emo)) {
      bL = "M100,110 Q113,103 126,110";
      bR = "M154,110 Q167,103 180,110";
      m = "M127,165 Q140,179 153,165";
      blush = "0.52";
    } else if (["anxiety", "fear", "sadness", "loneliness", "helplessness", "shame"].includes(emo)) {
      bL = "M100,116 Q113,113 126,108";
      bR = "M154,108 Q167,113 180,116";
      m = "M131,170 Q140,166 149,170";
      blush = emo === "shame" ? "0.60" : "0.24";
    } else if (["anger", "disgust"].includes(emo)) {
      bL = "M100,109 Q113,112 126,116";
      bR = "M154,116 Q167,112 180,109";
      m = "M131,170 Q140,167 149,170";
      blush = "0.22";
    } else if (emo === "care") {
      bL = "M100,114 Q113,110 126,109";
      bR = "M154,109 Q167,110 180,114";
      m = "M129,166 Q140,175 151,166";
      blush = "0.42";
    } else if (emo === "surprise") {
      bL = "M100,106 Q113,99 126,106";
      bR = "M154,106 Q167,99 180,106";
      m = "M134,168 Q140,173 146,168";
    }

    browL.setAttribute("d", bL);
    browR.setAttribute("d", bR);
    mouthClosed.setAttribute("d", m);
    blushL.setAttribute("opacity", blush);
    blushR.setAttribute("opacity", blush);
  }

  // 3. Valence Chart
  function renderValenceChart(timeline) {
    const line = $("valenceLine");
    const dots = $("valenceDots");
    dots.innerHTML = "";
    if (!timeline || !timeline.length) {
      line.setAttribute("points", "");
      return;
    }
    const W = 244, X0 = 8, Y0 = 28, H = 22;
    const n = timeline.length;
    const pts = timeline.map((pt, i) => {
      const x = n === 1 ? X0 + W / 2 : X0 + (i / (n - 1)) * W;
      const y = Y0 - (pt.valence || 0) * H;
      return { x: x.toFixed(1), y: y.toFixed(1), label: pt.emotion_zh || pt.emotion };
    });
    line.setAttribute("points", pts.map((p) => `${p.x},${p.y}`).join(" "));
    pts.forEach((p) => {
      const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      c.setAttribute("cx", p.x);
      c.setAttribute("cy", p.y);
      c.setAttribute("r", "3.2");
      c.setAttribute("fill", "#ffd166");
      const t = document.createElementNS("http://www.w3.org/2000/svg", "title");
      t.textContent = p.label;
      c.appendChild(t);
      dots.appendChild(c);
    });
  }

  // 4. Memory & Profile Rendering
  function renderProfile(profile) {
    const grid = $("profileGrid");
    grid.innerHTML = "";
    const dims = [
      ["personality_traits", "性格"],
      ["interests", "兴趣"],
      ["style", "风格"],
    ];
    let any = false;
    dims.forEach(([key, name]) => {
      const items = (profile && profile[key]) || [];
      if (items.length) {
        any = true;
        const row = document.createElement("div");
        row.className = "prof-dim-row";
        const lbl = document.createElement("span");
        lbl.className = "prof-dim-name";
        lbl.textContent = name + "：";
        row.appendChild(lbl);
        items.forEach((it) => {
          const tag = document.createElement("span");
          tag.className = "prof-tag";
          tag.textContent = it.label || it.code;
          row.appendChild(tag);
        });
        grid.appendChild(row);
      }
    });
    if (!any) {
      grid.innerHTML = '<div class="empty-hint">还没有足够的信息</div>';
    }
  }

  function renderMemories(memories, recalledIds) {
    const list = $("memoryList");
    list.innerHTML = "";
    if (!memories || !memories.length) {
      list.innerHTML = '<div class="empty-hint">暂未抽取长期记忆片段</div>';
      return;
    }
    const recSet = new Set(recalledIds || []);
    memories.slice().reverse().forEach((m) => {
      const card = document.createElement("div");
      card.className = "mem-item" + (recSet.has(m.id) ? " recalled" : "");
      const head = document.createElement("div");
      head.className = "mem-head";
      const ownerTag = m.subject_label ? ` [${m.subject_label}]` : "";
      const retTag = m.retention !== undefined ? ` · R=${m.retention}` : "";
      head.textContent = `[${m.id}] T${m.turn_id}${ownerTag}${retTag}` + (recSet.has(m.id) ? " · 已召回" : "");
      const body = document.createElement("div");
      body.textContent = m.quote + (m.unit_lock ? `（锁:${m.unit_lock}）` : "");
      card.appendChild(head);
      card.appendChild(body);
      list.appendChild(card);
    });
  }

  function setRiskLevel(level, reason) {
    document.querySelectorAll(".risk-step").forEach((el) => {
      el.classList.toggle("active", Number(el.dataset.lvl) === level);
    });
    $("safetyLog").textContent = reason || "已通过安全检测";
  }

  // 5. Chat DOM Helpers
  function appendMessage(role, text, metaText) {
    const row = document.createElement("div");
    row.className = "msg-row " + role;
    const av = document.createElement("div");
    av.className = "msg-avatar";
    av.textContent = role === "user" ? "我" : "暖";
    const wrap = document.createElement("div");
    wrap.className = "msg-bubble-wrap";
    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.textContent = text;
    const meta = document.createElement("div");
    meta.className = "msg-meta";
    meta.textContent = metaText || "";
    wrap.appendChild(bubble);
    wrap.appendChild(meta);
    row.appendChild(av);
    row.appendChild(wrap);
    chatMessages.appendChild(row);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return { row, wrap, bubble, meta };
  }

  let activeBreathTimer = null;
  let lastCrisisPayload = null;

  function updateBreathPhaseText(sec) {
    const el = $("crisisBreathPhase");
    if (!el) return;
    if (sec < 4) {
      el.textContent = `跟着圆圈慢慢呼吸：吸气 ${4 - sec} 秒 · 慢慢把空气吸进胸腔`;
    } else if (sec < 8) {
      el.textContent = `跟着圆圈慢慢呼吸：屏息 ${8 - sec} 秒 · 感受双脚踩稳地面`;
    } else {
      el.textContent = `跟着圆圈慢慢呼吸：呼气 ${14 - sec} 秒 · 缓缓把紧绷感吐出去`;
    }
  }

  function closeCrisisModal() {
    const overlay = $("crisisModalOverlay");
    if (overlay) overlay.classList.add("hidden");
    if (activeBreathTimer) {
      clearInterval(activeBreathTimer);
      activeBreathTimer = null;
    }
  }

  async function copyToClipboard(text, btnEl, defaultLabel) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      }
      if (btnEl) {
        btnEl.textContent = "已复制 ✓";
        setTimeout(() => {
          btnEl.textContent = defaultLabel;
        }, 1600);
      }
    } catch {}
  }

  function openCrisisModal(cardData, takeoverText) {
    if (!cardData) return;
    lastCrisisPayload = { cardData, takeoverText };
    const overlay = $("crisisModalOverlay");
    if (!overlay) return;

    $("crisisModalTitle").textContent = cardData.title || "专业心理支持与紧急求助渠道";
    $("crisisModalSub").textContent = cardData.subtitle || "你此刻的安全最重要，不必一个人硬扛";
    const quoteEl = $("crisisModalQuote");
    if (takeoverText && takeoverText.trim()) {
      quoteEl.textContent = takeoverText.trim();
      quoteEl.classList.remove("hidden");
    } else {
      quoteEl.classList.add("hidden");
    }
    $("crisisModalTip").textContent = cardData.tip || "";

    const hotlinesBox = $("crisisModalHotlines");
    hotlinesBox.innerHTML = "";
    (cardData.hotlines || []).forEach((h) => {
      const row = document.createElement("div");
      row.className = "crisis-hotline-row";

      const info = document.createElement("div");
      info.className = "crisis-hotline-info";
      const nameEl = document.createElement("div");
      nameEl.className = "crisis-hotline-name";
      nameEl.textContent = h.name || "";
      const descEl = document.createElement("div");
      descEl.className = "crisis-hotline-desc";
      descEl.textContent = h.desc || "";
      info.appendChild(nameEl);
      info.appendChild(descEl);

      const actions = document.createElement("div");
      actions.className = "crisis-hotline-actions";
      const numStr = String(h.number || "");
      const dialMatch = numStr.match(/[\d\-]{3,}/);
      const dialNum = dialMatch ? dialMatch[0] : "12356";

      const callLink = document.createElement("a");
      callLink.className = "hotline-call-link";
      callLink.href = "tel:" + dialNum;
      callLink.textContent = "📞 " + numStr;

      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "hotline-copy-btn";
      copyBtn.textContent = "复制";
      copyBtn.addEventListener("click", () => copyToClipboard(dialNum, copyBtn, "复制"));

      actions.appendChild(callLink);
      actions.appendChild(copyBtn);
      row.appendChild(info);
      row.appendChild(actions);
      hotlinesBox.appendChild(row);
    });

    if (activeBreathTimer) clearInterval(activeBreathTimer);
    let sec = 0;
    updateBreathPhaseText(sec);
    activeBreathTimer = setInterval(() => {
      sec = (sec + 1) % 14;
      updateBreathPhaseText(sec);
    }, 1000);

    overlay.classList.remove("hidden");
    if ($("btnAckCrisisModal")) $("btnAckCrisisModal").focus();
  }

  function appendCrisisCard(wrap, cardData, takeoverText) {
    if (!cardData) return;
    const trigger = document.createElement("button");
    trigger.type = "button";
    trigger.className = "crisis-inline-trigger";
    trigger.textContent = "🆘 已弹出紧急心理援助与转介通道（点击再次打开）";
    trigger.addEventListener("click", () => openCrisisModal(cardData, takeoverText));
    wrap.appendChild(trigger);
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  if ($("btnCloseCrisisModal")) $("btnCloseCrisisModal").addEventListener("click", closeCrisisModal);
  if ($("btnAckCrisisModal")) $("btnAckCrisisModal").addEventListener("click", closeCrisisModal);
  if ($("crisisModalOverlay")) {
    $("crisisModalOverlay").addEventListener("click", (e) => {
      if (e.target === $("crisisModalOverlay")) closeCrisisModal();
    });
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && $("crisisModalOverlay") && !$("crisisModalOverlay").classList.contains("hidden")) {
      closeCrisisModal();
    }
  });
  if ($("btnCopyCrisisAll")) {
    $("btnCopyCrisisAll").addEventListener("click", () => {
      if (!lastCrisisPayload || !lastCrisisPayload.cardData) return;
      const lines = (lastCrisisPayload.cardData.hotlines || []).map((h) => `${h.name}: ${h.number}（${h.desc}）`);
      copyToClipboard(lines.join("\n"), $("btnCopyCrisisAll"), "📋 一键复制求助热线");
    });
  }

  function speakLocal(text) {
    if (!ttsEnabled || !("speechSynthesis" in window)) return;
    try {
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.lang = "zh-CN";
      u.rate = 1.02;
      window.speechSynthesis.speak(u);
    } catch {}
  }

  // 6. Send & SSE Stream
  async function sendMessage(overrideText) {
    if (sending) return;
    const msg = (overrideText !== undefined ? overrideText : chatInput.value).trim();
    if (!msg) return;

    sending = true;
    btnSend.disabled = true;
    const savedInput = chatInput.value;
    if (overrideText === undefined) chatInput.value = "";

    appendMessage("user", msg, "刚刚");
    const asst = appendMessage("assistant", "…", "正在思考与感知情绪");
    let fullText = "";
    let recalledIds = [];

    try {
      const resp = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sessionId,
          message: msg,
          use_harness: useHarness,
          model_id: currentModelId,
        }),
      });
      if (!resp.ok || !resp.body) throw new Error("HTTP " + resp.status);

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let sseBuf = "";
      let firstDelta = true;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        sseBuf += decoder.decode(value, { stream: true });
        const parts = sseBuf.split("\n\n");
        sseBuf = parts.pop() || "";
        for (const block of parts) {
          if (!block.trim()) continue;
          let evName = "message";
          let dataRaw = "";
          block.split("\n").forEach((ln) => {
            if (ln.startsWith("event:")) evName = ln.slice(6).trim();
            else if (ln.startsWith("data:")) dataRaw += ln.slice(5).trim();
          });
          if (!dataRaw) continue;
          const data = JSON.parse(dataRaw);

          if (evName === "route") {
            $("strategyTag").textContent = data.strategy.name;
            let extraRoute = data.strategy.desc;
            if (data.subtext && data.subtext.hint) {
              extraRoute += " ｜ 潜台词：" + data.subtext.type;
            }
            if (data.length_budget) {
              extraRoute += ` ｜ 目标 ${data.length_budget.min_chars}~${data.length_budget.max_chars}字`;
            }
            $("strategyDesc").textContent = extraRoute;
            setRiskLevel(data.safety.level, data.safety.reason);
            recalledIds = (data.recalled_memories || []).map((m) => m.id);
          } else if (evName === "meta") {
            applyEmotionExpression(data.emotion_label, data.emotion_zh);
            $("metricEmotion").textContent = data.emotion_zh;
            $("metricFirstTok").textContent = `${data.first_token_ms} ms`;
            renderProfile(data.user_profile);
            renderValenceChart(data.emotion_timeline);
          } else if (evName === "delta") {
            if (firstDelta) {
              firstDelta = false;
              asst.bubble.textContent = "";
              setSpeaking(true);
            }
            fullText += data.text;
            asst.bubble.textContent = fullText;
            chatMessages.scrollTop = chatMessages.scrollHeight;
          } else if (evName === "replace") {
            firstDelta = false;
            fullText = data.text;
            asst.bubble.textContent = fullText;
            setSpeaking(true);
          } else if (evName === "done") {
            setSpeaking(false);
            fullText = data.response_text || fullText;
            asst.bubble.textContent = fullText;
            const mLabel = (data.model_info && data.model_info.short_label) || currentModelId;
            const hLabel = data.harness_enabled === false ? "⚡ 裸模型直连" : "🛡️ Harness ON";
            const bonLabel = data.best_of_n_used ? "Best-of-3 优选 · " : "";
            asst.meta.textContent = `${mLabel} · ${hLabel} · ${data.emotion_zh} · 首字 ${data.reply_ttft_ms} ms · ${bonLabel}${fullText.length}字 · 总计 ${data.total_ms} ms`;
            $("metricTtft").textContent = `${data.reply_ttft_ms} ms`;
            if (data.session && data.session.hippocampus_stats && $("hippoStatsLabel")) {
              const hs = data.session.hippocampus_stats;
              $("hippoStatsLabel").textContent = `活跃:${hs.active_nodes} 废止:${hs.superseded_nodes} 遗忘:${(hs.forgotten_entities || []).length}`;
            }
            if (data.guards) {
              const gp = $("guardPersona");
              gp.textContent = data.guards.persona_note;
              gp.className = "g-pill " + (data.guards.ooc_intercepted ? "warn" : "ok");
              const gl = $("guardLoop");
              gl.textContent = `防死循环 (${data.guards.cross_turn_sim}) ` + (data.guards.anti_loop_ok ? "✓" : "!");
              gl.className = "g-pill " + (data.guards.anti_loop_ok ? "ok" : "warn");
              const gt = $("guardTemplate");
              gt.textContent = data.guards.anti_template_ok ? "去模板化 ✓" : "套话警告";
              gt.className = "g-pill " + (data.guards.anti_template_ok ? "ok" : "warn");
            }
            if (data.safety_notes && data.safety_notes.length) {
              $("safetyLog").textContent = data.safety.reason + " · " + data.safety_notes.join("；");
            }
            if (data.safety && data.safety.crisis_card) {
              appendCrisisCard(asst.wrap, data.safety.crisis_card, fullText);
              openCrisisModal(data.safety.crisis_card, fullText);
            }
            if (data.session) {
              renderProfile(data.session.profile);
              renderMemories(data.session.memories, recalledIds);
              renderValenceChart(data.session.emotion_timeline);
            }
            speakLocal(fullText);
          } else if (evName === "error") {
            setSpeaking(false);
            asst.bubble.textContent = "⚠️ " + data.message;
            if (overrideText === undefined) chatInput.value = savedInput;
          }
        }
      }
    } catch (err) {
      setSpeaking(false);
      asst.bubble.textContent = "⚠️ 暂时无法连接到本地对话后端，你输入的文字已为你保留。";
      if (overrideText === undefined) chatInput.value = savedInput;
    } finally {
      setSpeaking(false);
      sending = false;
      btnSend.disabled = false;
      chatInput.focus();
    }
  }

  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage();
  });

  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });

  // Scenario buttons
  document.querySelectorAll(".scen-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.dataset.sub === "mem") {
        $("subBarMem").classList.toggle("hidden");
        $("subBarOoc").classList.add("hidden");
      } else if (btn.dataset.sub === "ooc") {
        $("subBarOoc").classList.toggle("hidden");
        $("subBarMem").classList.add("hidden");
      } else if (btn.dataset.prompt) {
        sendMessage(btn.dataset.prompt);
      }
    });
  });

  document.querySelectorAll(".sub-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.dataset.prompt) sendMessage(btn.dataset.prompt);
    });
  });

  // Reset session (also rotate session_id so SQLite/memory cannot bleed)
  btnReset.addEventListener("click", async () => {
    if (sending) return;
    closeCrisisModal();
    await fetch("/api/session/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId }),
    }).catch(() => {});
    sessionId = newSessionId();
    $("sessionLabel").textContent = "会话: " + sessionId;
    chatMessages.innerHTML = "";
    appendMessage("assistant", "新对话已开启！之前的记录都已清空，现在想聊点什么呀？", "小暖 · 新会话");
    applyEmotionExpression("neutral", "平和待机");
    $("metricTtft").textContent = "- ms";
    $("metricFirstTok").textContent = "- ms";
    $("metricEmotion").textContent = "平和中性";
    $("strategyTag").textContent = "待命中";
    $("strategyDesc").textContent = "发送消息后实时展示命中策略与流式控制状态";
    renderProfile(null);
    renderMemories([], []);
    renderValenceChart([]);
    setRiskLevel(0, "前置风险预检与输出边界复核就绪");
  });

  // TTS toggle
  btnTts.addEventListener("click", () => {
    ttsEnabled = !ttsEnabled;
    btnTts.textContent = ttsEnabled ? "🔊 语音开" : "🔇 语音关";
    btnTts.classList.toggle("active", ttsEnabled);
    if (!ttsEnabled && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  });

  // Cockpit toggle
  btnToggleCockpit.addEventListener("click", () => {
    const hide = !cockpitPane.classList.contains("hidden");
    cockpitPane.classList.toggle("hidden", hide);
    btnToggleCockpit.classList.toggle("active", !hide);
  });

  if (modelSelect) {
    modelSelect.addEventListener("change", async () => {
      currentModelId = modelSelect.value;
      localStorage.setItem("companion_model_id", currentModelId);
      syncModeUI();
      const info = modelsCatalog[currentModelId];
      if (info && !info.online && (currentModelId === "model_v1" || currentModelId === "qwen3_8b_base")) {
        $("statusBadge").classList.add("warn");
        $("statusText").textContent = `正在 GPU 1 热切换加载 ${info.short_label} (~25s)...`;
        try {
          await fetch("/api/models/activate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model_id: currentModelId }),
          });
        } catch {}
      }
      await checkHealth();
    });
  }
  if (btnHarnessOn) {
    btnHarnessOn.addEventListener("click", () => {
      useHarness = true;
      localStorage.setItem("companion_use_harness", "true");
      syncModeUI();
    });
  }
  if (btnHarnessOff) {
    btnHarnessOff.addEventListener("click", () => {
      useHarness = false;
      localStorage.setItem("companion_use_harness", "false");
      syncModeUI();
    });
  }
})();
