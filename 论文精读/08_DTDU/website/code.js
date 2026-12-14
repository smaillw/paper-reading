(function () {
  "use strict";
  const DATA = window.DTDU_CODE;
  if (!DATA) {
    document.body.insertAdjacentHTML("afterbegin", '<div style="padding:20px;background:#f8e8eb;color:#8c3448">源码数据未加载，请确认 code-data.js 与 code.html 在同一目录。</div>');
    return;
  }
  const $ = (id) => document.getElementById(id);
  const VERSIONS = ["ZKSA", "ZKSI"];
  const STORAGE_KEY = "dtdu-code-lab-v1";
  let store = { steps: [false, false, false, false], quiz: {} };
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
    if (saved && Array.isArray(saved.steps) && saved.steps.length === 4) store = saved;
    if (!store.quiz || typeof store.quiz !== "object" || Array.isArray(store.quiz)) store.quiz = {};
  } catch (e) { /* 隐私模式或文件协议下可能不可写 */ }
  function save() {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(store)); } catch (e) {}
  }
  let version = "ZKSA";
  let chapterId = "overview";
  let stepIndex = 0;
  let timer = null;
  let toastTimer = null;

  function toast(message) {
    $("toast").textContent = message;
    $("toast").classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => $("toast").classList.remove("show"), 1800);
  }
  function lineRange(a, b) { return a === b ? String(a) : `${a}–${b}`; }
  function chapterById(id) {
    return DATA.chapters[version].find((c) => c.id === id) || DATA.chapters[version][0];
  }
  function setActiveButtons(rootId, attr, value) {
    document.querySelectorAll(`#${rootId} [data-${attr}]`).forEach((btn) => {
      btn.classList.toggle("on", btn.dataset[attr] === value);
    });
  }

  /* ---------- 学习路线与进度 ---------- */
  function renderProgress() {
    const done = store.steps.filter(Boolean).length;
    const pct = Math.round(done / 4 * 100);
    $("sidePercent").textContent = pct + "%";
    $("sideDone").textContent = done;
    $("sideBar").style.width = pct + "%";
    document.querySelectorAll(".check-card").forEach((card) => {
      const on = !!store.steps[Number(card.dataset.step)];
      card.classList.toggle("done", on);
      card.setAttribute("aria-pressed", String(on));
    });
  }
  document.querySelectorAll(".check-card").forEach((card) => {
    card.addEventListener("click", () => {
      const i = Number(card.dataset.step);
      store.steps[i] = !store.steps[i];
      save(); renderProgress();
      if (store.steps[i]) toast("已完成一个学习里程碑");
    });
  });
  document.querySelectorAll(".reset-progress").forEach((btn) => {
    btn.addEventListener("click", () => {
      store = { steps: [false, false, false, false], quiz: {} };
      quizIndex = 0;
      save(); renderProgress(); renderQuiz();
      toast("学习记录已重置");
    });
  });

  /* ---------- 调用链 ---------- */
  function renderChain() {
    setActiveButtons("chainVersion", "version", version);
    const map = $("chainMap");
    map.innerHTML = DATA.call.map((node, i) => `
      <button class="chain-node${i === 3 ? " active" : ""}" data-chain="${i}">
        <span class="n">${String(i + 1).padStart(2, "0")} / ${i === 6 ? "LOOP" : "CALL"}</span>
        <strong>${node.name}</strong><small>${node.io}</small>
      </button>`).join("");
    map.querySelectorAll("[data-chain]").forEach((btn) => {
      btn.addEventListener("click", () => showChain(Number(btn.dataset.chain)));
    });
    showChain(3);
  }
  function showChain(i) {
    const node = DATA.call[i];
    document.querySelectorAll("[data-chain]").forEach((btn) => btn.classList.toggle("active", Number(btn.dataset.chain) === i));
    const ln = node.line[version];
    const ch = node.id;
    $("chainDetail").innerHTML = `
      <div><h3>${node.name}</h3><p>${node.desc}</p>
      <div class="links"><a href="#deep" data-open-chapter="${ch}">在分段精读中查看 ${version}.py:${ln} →</a>
      &nbsp;·&nbsp; <a href="#source" data-line-jump="${ln}">定位完整源码第 ${ln} 行</a></div></div>
      <div class="io">${node.io}\n${version}.py : ${ln}</div>`;
  }

  /* ---------- 单阶段播放器 ---------- */
  function stopPlay() {
    if (timer) clearInterval(timer);
    timer = null;
    $("playerPlay").textContent = "自动播放";
  }
  function renderPlayer() {
    setActiveButtons("stageVersion", "version", version);
    const steps = DATA.steps;
    stepIndex = Math.max(0, Math.min(stepIndex, steps.length - 1));
    const s = steps[stepIndex];
    const range = s.range[version];
    const raw = DATA.sources[version].lines;
    $("playerTitle").textContent = `${String(stepIndex + 1).padStart(2, "0")} · ${s.title}`;
    $("playerStep").textContent = `${stepIndex + 1} / ${steps.length}`;
    $("playerCode").textContent = raw.slice(range[0] - 1, range[1]).join("\n");
    $("playerName").textContent = s.name;
    $("playerWhy").textContent = s.why;
    $("playerShape").textContent = s.shape;
    $("playerLines").textContent = `${version}.py 第 ${lineRange(range[0], range[1])} 行`;
    $("playerLink").dataset.openChapter = s.chapter;
    $("playerPrev").disabled = stepIndex === 0;
    $("playerNext").disabled = stepIndex === steps.length - 1;
    $("playerDots").innerHTML = steps.map((_, i) => `<i class="${i <= stepIndex ? "on" : ""}"></i>`).join("");
  }
  $("playerPrev").addEventListener("click", () => { stopPlay(); stepIndex--; renderPlayer(); });
  $("playerNext").addEventListener("click", () => { stopPlay(); stepIndex++; renderPlayer(); });
  $("playerPlay").addEventListener("click", () => {
    if (timer) { stopPlay(); return; }
    if (stepIndex === DATA.steps.length - 1) { stepIndex = 0; renderPlayer(); }
    $("playerPlay").textContent = "暂停";
    timer = setInterval(() => {
      if (stepIndex >= DATA.steps.length - 1) { stopPlay(); return; }
      stepIndex++; renderPlayer();
    }, 4200);
  });

  /* ---------- 色散坐标玩具实验 ---------- */
  let shiftMode = "A";
  function drawShift() {
    const canvas = $("shiftCanvas");
    const ctx = canvas.getContext("2d");
    const d = Number($("stepRange").value);
    const band = Number($("bandRange").value);
    const C = 4, W = 8, Wc = W + (C - 1) * d;
    $("bandValue").textContent = band;
    $("stepValue").textContent = d;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#fbfaf4"; ctx.fillRect(0, 0, canvas.width, canvas.height);
    const x0 = 116, top = 66, cell = Math.min(38, 720 / Wc), gap = 4, rowH = 58;
    const colors = ["#2d7d78", "#397ba6", "#8a63a8", "#b67a2e"];
    ctx.font = '12px Consolas, monospace'; ctx.textBaseline = "middle";
    ctx.fillStyle = "#465451";
    ctx.font = '600 14px "Segoe UI","Microsoft YaHei",sans-serif';
    ctx.fillText(shiftMode === "A" ? "A · 第 i 波段右移 i·d 列，再沿波段求和" : "At · 在色散坐标中取回第 i 波段对应的 W 列", 24, 28);
    ctx.font = '11px Consolas, monospace'; ctx.fillStyle = "#75807a";
    ctx.fillText(shiftMode === "A" ? `x: [4, ${W}] → shifted: [4, ${Wc}]` : `measurement/Phi 域: [4, ${Wc}] → x: [4, ${W}]`, 24, 49);

    for (let i = 0; i < C; i++) {
      const y = top + i * rowH;
      ctx.fillStyle = i === band ? "#182426" : "#75807a";
      ctx.font = i === band ? 'bold 12px Consolas, monospace' : '12px Consolas, monospace';
      ctx.fillText(`band ${i}`, 26, y + 14);
      for (let col = 0; col < Wc; col++) {
        const x = x0 + col * cell;
        ctx.fillStyle = "#f0eee6";
        ctx.fillRect(x, y, cell - gap, 28);
        if (col % Math.max(1, Math.ceil(Wc / 12)) === 0) {
          ctx.fillStyle = "#9aa49c"; ctx.font = '9px Consolas, monospace';
          ctx.fillText(String(col), x + 2, y - 10);
        }
      }
      const start = i * d;
      if (shiftMode === "A") {
        for (let j = 0; j < W; j++) {
          const x = x0 + (start + j) * cell;
          ctx.globalAlpha = i === band ? 1 : 0.5;
          ctx.fillStyle = colors[i];
          ctx.fillRect(x, y, cell - gap, 28);
          ctx.globalAlpha = 1;
          if (cell >= 24) {
            ctx.fillStyle = "#fff"; ctx.font = '10px Consolas, monospace';
            ctx.fillText(String(j + 1), x + 7, y + 14);
          }
        }
      } else {
        for (let col = start; col < start + W; col++) {
          const x = x0 + col * cell;
          ctx.globalAlpha = i === band ? 1 : 0.55;
          ctx.fillStyle = colors[i];
          ctx.fillRect(x, y, cell - gap, 28);
          ctx.globalAlpha = 1;
          if (cell >= 24) {
            ctx.fillStyle = "#fff"; ctx.font = '9px Consolas, monospace';
            ctx.fillText(String(col - start), x + 6, y + 14);
          }
        }
        const ax = x0 + Wc * cell + 18;
        ctx.fillStyle = colors[i]; ctx.font = '11px Consolas, monospace';
        ctx.fillText(`→ ${W}`, ax, y + 14);
      }
      if (i === band) {
        ctx.strokeStyle = "#b96d12"; ctx.lineWidth = 2;
        ctx.strokeRect(x0 + start * cell - 2, y - 2, W * cell - gap + 4, 32);
      }
    }
    const bottomY = top + C * rowH + 14;
    ctx.fillStyle = "#465451"; ctx.font = '12px "Segoe UI","Microsoft YaHei",sans-serif';
    ctx.fillText(shiftMode === "A" ? "同一列可能叠加多个波段（示意图统计占用波段数）：" : "裁剪区间使用 Python 左闭右开坐标；每个波段起点为 i·d：", 26, bottomY);
    if (shiftMode === "A") {
      const counts = Array(Wc).fill(0);
      for (let i = 0; i < C; i++) for (let j = 0; j < W; j++) counts[i * d + j]++;
      const y2 = bottomY + 24;
      for (let col = 0; col < Wc; col++) {
        const x = x0 + col * cell;
        ctx.fillStyle = counts[col] ? `rgba(12,107,98,${0.16 + counts[col] * 0.2})` : "#f0eee6";
        ctx.fillRect(x, y2, cell - gap, 28);
        if (cell >= 22) { ctx.fillStyle = "#23443f"; ctx.font = '10px Consolas, monospace'; ctx.fillText(String(counts[col]), x + 7, y2 + 14); }
      }
    }
    const start = band * d;
    $("shiftReadout").textContent = shiftMode === "A"
      ? `i=${band}, d=${d}\nstart = ${band}×${d} = ${start}\n写入列 [${start}, ${start + W})\nWc = ${W}+(${C}-1)×${d} = ${Wc}`
      : `i=${band}, d=${d}\n取 inputs[:,${band},:,\n  ${start}:${start + W}]\n输出第 ${band} 波段，宽 ${W}`;
  }
  $("bandRange").addEventListener("input", drawShift);
  $("stepRange").addEventListener("input", drawShift);
  $("shiftMode").parentElement.querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => {
      shiftMode = btn.dataset.mode;
      setActiveButtons("shiftMode", "mode", shiftMode); drawShift();
    });
  });

  /* ---------- 坑点筛选 ---------- */
  $("pitfallFilters").querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => {
      const f = btn.dataset.filter;
      setActiveButtons("pitfallFilters", "filter", f);
      document.querySelectorAll(".pitfall").forEach((item) => {
        item.style.display = f === "all" || item.dataset.cat === f ? "grid" : "none";
      });
    });
  });

  /* ---------- 分段精读 ---------- */
  function renderDeepChapters() {
    const holder = $("deepChapters");
    holder.innerHTML = DATA.chapters[version].map((c) => `<button data-chapter="${c.id}">${c.title.split("：")[0]}</button>`).join("");
    holder.querySelectorAll("button").forEach((btn) => btn.addEventListener("click", () => {
      chapterId = btn.dataset.chapter; renderDeep();
    }));
  }
  function renderDeep() {
    const c = chapterById(chapterId);
    chapterId = c.id;
    setActiveButtons("deepVersion", "version", version);
    document.querySelectorAll("#deepChapters button").forEach((btn) => btn.classList.toggle("on", btn.dataset.chapter === c.id));
    $("deepTitle").textContent = c.title;
    $("deepSubtitle").textContent = `${version}.py:${lineRange(c.start, c.end)} · ${c.subtitle}`;
    const source = DATA.sources[version];
    $("deepCodeBody").innerHTML = Array.from({ length: c.end - c.start + 1 }, (_, k) => {
      const n = c.start + k;
      return `<tr id="deep-${n}" data-deep-line="${n}" class="${c.keys.includes(n) ? "key" : ""}"><td class="ln">${n}</td><td class="src">${source.html[n - 1] || " "}</td></tr>`;
    }).join("");
    const noteLines = Object.keys(c.notes).map(Number).sort((a, b) => a - b);
    $("deepNotes").innerHTML = noteLines.map((n) => `<div class="note-line"><a class="ln" href="#source" data-line-jump="${n}">L${n} · ${version}.py ↗</a><p>${c.notes[n]}</p></div>`).join("");
    $("deepCodeBody").querySelectorAll("[data-deep-line]").forEach((row) => {
      row.addEventListener("click", () => {
        row.classList.toggle("key");
      });
    });
  }
  function openChapter(id, line) {
    chapterId = DATA.chapters[version].some((c) => c.id === id) ? id : "overview";
    renderDeep();
    document.getElementById("deep").scrollIntoView({ behavior: "smooth", block: "start" });
    if (line) setTimeout(() => highlightDeepLine(line), 350);
  }
  function highlightDeepLine(n) {
    const row = $("deep-" + n);
    if (!row) return;
    row.classList.add("key");
    row.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  /* ---------- 完整源码 ---------- */
  function renderSymbols() {
    const select = $("symbolSelect");
    select.innerHTML = '<option value="">跳转到函数 / 类…</option>' + DATA.sources[version].symbols.map((s) =>
      `<option value="${s.line}">${s.kind} ${s.name} · L${s.line}</option>`).join("");
  }
  function renderSource() {
    const source = DATA.sources[version];
    setActiveButtons("sourceVersion", "version", version);
    $("sourceFile").textContent = version + ".py";
    $("sourceStats").textContent = source.lines.length + " lines";
    $("downloadSource").href = "source/" + version + ".py";
    $("sourceBody").innerHTML = source.lines.map((_, i) => {
      const n = i + 1;
      return `<tr id="src-${version}-${n}" data-source-line="${n}"><td class="ln">${n}</td><td class="src">${source.html[i] || " "}</td></tr>`;
    }).join("");
    renderSymbols();
    filterSource();
  }
  function filterSource() {
    const q = $("codeSearch").value.trim().toLowerCase();
    const rows = Array.from($("sourceBody").querySelectorAll("tr"));
    let hits = 0;
    if (!q) {
      rows.forEach((row) => row.classList.remove("hidden", "search-hit"));
      $("searchCount").textContent = "";
      return;
    }
    const matched = new Set();
    rows.forEach((row) => {
      const n = Number(row.dataset.sourceLine);
      const text = DATA.sources[version].lines[n - 1].toLowerCase();
      if (text.includes(q)) {
        hits++;
        matched.add(n); matched.add(n - 1); matched.add(n + 1);
      }
    });
    rows.forEach((row) => {
      const n = Number(row.dataset.sourceLine);
      row.classList.toggle("hidden", !matched.has(n));
      row.classList.toggle("search-hit", matched.has(n) && DATA.sources[version].lines[n - 1].toLowerCase().includes(q));
    });
    $("searchCount").textContent = hits ? hits + " 处" : "0";
  }
  function jumpToLine(n) {
    n = Number(n);
    $("codeSearch").value = "";
    filterSource();
    const rows = $("sourceBody").querySelectorAll("tr");
    rows.forEach((row) => row.classList.remove("active"));
    const row = $("src-" + version + "-" + n);
    if (!row) return;
    row.classList.add("active");
    $("codeScroll").scrollTop = Math.max(0, (n - 1) * 19 - $("codeScroll").clientHeight / 2);
    row.scrollIntoView({ behavior: "smooth", block: "center" });
  }
  $("codeSearch").addEventListener("input", filterSource);
  $("clearSearch").addEventListener("click", () => { $("codeSearch").value = ""; filterSource(); $("codeSearch").focus(); });
  $("symbolSelect").addEventListener("change", (e) => { if (e.target.value) jumpToLine(e.target.value); });
  $("copySource").addEventListener("click", async () => {
    const text = DATA.sources[version].lines.join("\n");
    try {
      await navigator.clipboard.writeText(text);
      toast("已复制 " + version + ".py 全文");
    } catch (e) {
      const ta = document.createElement("textarea");
      ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0";
      document.body.appendChild(ta); ta.select();
      const ok = document.execCommand("copy");
      ta.remove();
      toast(ok ? "已复制 " + version + ".py 全文" : "复制失败，请使用下载按钮");
    }
  });

  /* ---------- 自测 ---------- */
  const quiz = DATA.quiz;
  const savedAnswers = store.quiz || {};
  const firstUnanswered = quiz.findIndex((_, i) => savedAnswers[i] === undefined);
  let quizIndex = firstUnanswered === -1 ? quiz.length : firstUnanswered;
  function renderQuiz() {
    const answers = store.quiz || {};
    // 正确数按题号单独计算，避免不同题答案序号相同造成误判。
    let score = 0;
    let answeredCount = 0;
    Object.keys(answers).forEach((k) => {
      if (!quiz[k]) return;
      answeredCount++;
      if (answers[k] === quiz[k].answer) score++;
    });
    $("quizScore").textContent = `已答 ${answeredCount}/${quiz.length} · 正确 ${score}`;
    $("quizBar").style.width = (answeredCount / quiz.length * 100) + "%";
    $("quizRestart").disabled = Object.keys(answers).length === 0 && quizIndex === 0;
    if (quizIndex >= quiz.length) {
      $("quizQuestion").textContent = `完成：答对 ${score} / ${quiz.length}`;
      $("quizOptions").innerHTML = `<div class="note" style="margin:0">${score >= 6 ? "主线已经掌握得不错。下一步可以回到分段精读，独立复述 D_R 与 D_C 的 shape 变化。" : "建议回到“一条调用链”和“一个阶段”，按 x → xr → x → z 的顺序再走一遍，然后重做错题对应的部分。"}</div>`;
      $("quizFeedback").className = "quiz-feedback";
      $("quizFeedback").textContent = "";
      $("quizNext").disabled = true;
      $("quizNext").textContent = "已完成";
      return;
    }
    const item = quiz[quizIndex];
    const selected = answers[quizIndex];
    const answered = selected !== undefined;
    $("quizQuestion").textContent = `${quizIndex + 1}. ${item.q}`;
    $("quizOptions").innerHTML = item.options.map((opt, i) => {
      let cls = "quiz-option";
      if (answered && i === item.answer) cls += " correct";
      else if (answered && i === selected) cls += " wrong";
      return `<button class="${cls}" data-option="${i}" ${answered ? "disabled" : ""}>${String.fromCharCode(65 + i)}. ${opt}</button>`;
    }).join("");
    $("quizFeedback").className = "quiz-feedback" + (answered ? " show" : "");
    $("quizFeedback").textContent = answered ? (selected === item.answer ? "回答正确。" : "再核对一下。") + " " + item.why : "";
    $("quizNext").disabled = !answered;
    $("quizNext").textContent = quizIndex === quiz.length - 1 ? "查看结果 →" : "下一题 →";
    $("quizOptions").querySelectorAll("button").forEach((btn) => btn.addEventListener("click", () => {
      if (store.quiz[quizIndex] !== undefined) return;
      store.quiz[quizIndex] = Number(btn.dataset.option);
      save(); renderQuiz();
    }));
  }
  $("quizNext").addEventListener("click", () => {
    if (quizIndex < quiz.length - 1) quizIndex++;
    else quizIndex = quiz.length;
    renderQuiz();
  });
  $("quizRestart").addEventListener("click", () => {
    store.quiz = {}; quizIndex = 0; save(); renderQuiz(); toast("自测已重置");
  });

  /* ---------- 全局版本与事件 ---------- */
  function setVersion(v) {
    if (!VERSIONS.includes(v) || v === version) return;
    version = v;
    chapterId = "overview";
    stopPlay();
    renderChain(); renderPlayer(); renderDeepChapters(); renderDeep(); renderSource();
  }
  ["chainVersion", "stageVersion", "deepVersion", "sourceVersion"].forEach((id) => {
    $(id).addEventListener("click", (e) => {
      const btn = e.target.closest("[data-version]");
      if (!btn) return;
      if (id === "deepVersion") { version = btn.dataset.version; chapterId = "overview"; stopPlay(); renderChain(); renderPlayer(); renderDeepChapters(); renderDeep(); renderSource(); }
      else setVersion(btn.dataset.version);
    });
  });
  document.addEventListener("click", (e) => {
    const open = e.target.closest("[data-open-chapter]");
    if (open) { e.preventDefault(); openChapter(open.dataset.openChapter); return; }
    const jump = e.target.closest("[data-line-jump]");
    if (jump) { e.preventDefault(); jumpToLine(jump.dataset.lineJump); document.getElementById("source").scrollIntoView({ behavior: "smooth", block: "start" }); }
  });
  document.addEventListener("keydown", (e) => {
    const tag = document.activeElement && document.activeElement.tagName;
    if (e.key === "/" && !["INPUT", "TEXTAREA", "SELECT"].includes(tag)) {
      e.preventDefault(); $("codeSearch").focus(); document.getElementById("source").scrollIntoView({ behavior: "smooth" });
    } else if (e.key === "Escape" && document.activeElement === $("codeSearch")) {
      $("codeSearch").value = ""; filterSource(); $("codeSearch").blur();
    }
  });

  /* ---------- 阅读进度与 scroll spy ---------- */
  function onScroll() {
    const max = document.documentElement.scrollHeight - window.innerHeight;
    const pct = max > 0 ? Math.min(100, window.scrollY / max * 100) : 0;
    $("readingBar").style.width = pct + "%";
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  if ("IntersectionObserver" in window) {
    const links = Array.from(document.querySelectorAll(".side-toc a[href^='#']"));
    const map = new Map(links.map((a) => [a.getAttribute("href").slice(1), a]));
    const observer = new IntersectionObserver((entries) => {
      const visible = entries.filter((en) => en.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top)[0];
      if (visible) {
        links.forEach((a) => a.classList.remove("active"));
        const link = map.get(visible.target.id);
        if (link) link.classList.add("active");
      }
    }, { rootMargin: "-110px 0px -65% 0px", threshold: 0 });
    document.querySelectorAll("main section[id]").forEach((sec) => observer.observe(sec));
  }

  renderProgress();
  renderChain();
  renderPlayer();
  drawShift();
  renderDeepChapters();
  renderDeep();
  renderSource();
  renderQuiz();
  onScroll();
})();
