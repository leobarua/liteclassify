/* Lite Classify Field Labelling: the helper's page. Plain JavaScript, no outside files. */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const KEY = new URLSearchParams(location.search).get("k") || "";
  const store = {
    get(k) { try { return JSON.parse(localStorage.getItem(k)); } catch (e) { return null; } },
    set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* private mode */ } },
    del(k) { try { localStorage.removeItem(k); } catch (e) { /* private mode */ } },
  };

  const S = {
    setId: null, token: null, info: null, sets: [],
    current: null,        // the new item the server handed out
    history: [],          // this helper's tags, newest first
    viewIdx: -1,          // -1 = the current item, else an index into history
    swapped: false,       // true = the zoomed-out view is the big one
    shownAt: 0, busy: false, progress: null,
  };

  // ---------- network ----------
  class ApiError extends Error { constructor(msg, status) { super(msg); this.status = status; } }
  async function api(path, opts = {}) {
    const headers = { "X-Join-Key": KEY };
    if (S.token) headers["X-Token"] = S.token;
    if (opts.body !== undefined) headers["Content-Type"] = "application/json";
    let resp;
    try {
      resp = await fetch(`api/${path}`, { method: opts.method || "GET", headers,
        body: opts.body === undefined ? undefined : JSON.stringify(opts.body), cache: "no-store" });
    } catch (e) {
      throw new ApiError("offline", 0);
    }
    let data = {};
    try { data = await resp.json(); } catch (e) { /* empty */ }
    if (!resp.ok) throw new ApiError(data.error || `Error ${resp.status}`, resp.status);
    return data;
  }
  const img = (rel) => `api/${S.setId}/${rel}?k=${encodeURIComponent(KEY)}&t=${encodeURIComponent(S.token)}`;

  // Tags waiting to reach the PC (kept on the device across a reload).
  const outboxKey = () => `fl_outbox_${S.setId}`;
  const outbox = () => store.get(outboxKey()) || [];
  function setOutbox(list) { list.length ? store.set(outboxKey(), list) : store.del(outboxKey()); }

  async function flushOutbox() {
    let list = outbox();
    let last = null;
    while (list.length) {
      const t = list[0];
      try {
        last = await api(`${S.setId}/tag`, { method: "POST", body: t });
      } catch (e) {
        if (e.status === 0 || e.status >= 500) throw e;   // try again later
        if (e.status === 401) throw e;
        toast(e.message);                                  // refused for good: drop it
      }
      list = outbox().slice(1);
      setOutbox(list);
    }
    return last;
  }

  let retryTimer = null;
  function goOffline() {
    $("offline").hidden = false;
    clearTimeout(retryTimer);
    retryTimer = setTimeout(async () => {
      try {
        const st = await flushOutbox();
        $("offline").hidden = true;
        applyState(st || await api(`${S.setId}/next`));
        loadHistory();
      } catch (e) {
        if (e.status === 401) return signOut(true);
        goOffline();
      }
    }, 3000);
  }

  // ---------- sign in ----------
  function show(id) {
    for (const s of document.querySelectorAll(".screen")) s.hidden = s.id !== id;
  }
  function joinError(msg) { $("join-error").textContent = msg || ""; }

  // Sign in once (name, then PIN), then choose a set. The same sign-in works in every set.
  async function loadSets() {
    const r = await api("sets");
    S.sets = r.sets;
    S.helpers = r.helpers || [];
    return r;
  }

  function hideSteps() {
    for (const id of ["step-name", "step-pin", "step-set"]) $(id).hidden = true;
  }

  async function startJoin() {
    show("join");
    joinError("");
    hideSteps();
    if (!KEY) { joinError("Open the link or scan the QR code shown on the host PC."); return; }
    let r;
    try {
      r = await loadSets();
    } catch (e) {
      joinError(e.status === 0 ? "Cannot reach the host PC. Check that you are on the same Wi-Fi or hotspot." : e.message);
      return;
    }
    if (S.token && r.alias) { S.alias = r.alias; return showSets(); }
    S.token = null;
    $("join-lead").textContent = "Choose your name, then a set to label.";
    $("step-name").hidden = false;
    const names = $("name-list");
    names.innerHTML = "";
    if (!S.helpers.length) { joinError("The host has not added any helpers yet."); return; }
    for (const a of S.helpers) {
      const c = document.createElement("button");
      c.className = "chip";
      c.textContent = a;
      c.onclick = () => { for (const x of names.children) x.classList.remove("selected"); c.classList.add("selected"); pickName(a); };
      names.appendChild(c);
    }
  }

  function pickName(alias) {
    S.alias = alias;
    $("step-pin").hidden = false;
    $("pin-title").textContent = `PIN for ${alias}`;
    $("pin").value = "";
    setTimeout(() => $("pin").focus(), 50);
  }

  $("step-pin").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    joinError("");
    try {
      const r = await api("login", { method: "POST", body: { alias: S.alias, pin: $("pin").value } });
      S.token = r.token;
      store.set("fl_session", { setId: null, token: S.token });
      await loadSets();
      showSets();
    } catch (e) {
      joinError(e.status === 0 ? "Cannot reach the host PC." : e.message);
    }
  });
  $("pin-back").onclick = () => { $("step-pin").hidden = true; };

  function showSets() {
    show("join");
    hideSteps();
    joinError("");
    $("join-lead").textContent = "Choose a set to label. You can switch sets at any time from Pause.";
    $("step-set").hidden = false;
    $("who-line").textContent = `Signed in as ${S.alias}`;
    const list = $("set-list");
    list.innerHTML = "";
    if (!S.sets.length) { joinError("No set is open for labelling right now."); return; }
    for (const s of S.sets) {
      const b = document.createElement("button");
      b.className = "choice";
      b.innerHTML = `<b></b><span class="muted small"></span>`;
      b.querySelector("b").textContent = s.name;
      const left = Math.max(0, s.total - s.done);
      b.querySelector("span").textContent = `${s.done} of ${s.total} done` + (s.mine ? ` · ${s.mine} by you` : "") +
        (left === 0 ? " · finished" : "");
      b.onclick = () => openSet(s.set_id);
      list.appendChild(b);
    }
  }

  async function openSet(setId) {
    joinError("");
    S.setId = setId;
    try {
      const info = await api(`${setId}/me`);
      store.set("fl_session", { setId, token: S.token });
      startLabel(info);
    } catch (e) {
      if (e.status === 401) return signOut(true);
      joinError(e.status === 0 ? "Cannot reach the host PC." : e.message);
    }
  }

  async function switchSet() {
    try { await flushOutbox(); } catch (e) { /* kept on the device; sent when that set is opened again */ }
    store.set("fl_session", { setId: null, token: S.token });
    S.setId = null;
    try { await loadSets(); } catch (e) { return goOffline(); }
    showSets();
  }
  $("switch-btn").onclick = switchSet;
  $("not-me").onclick = () => signOut(false);

  function signOut(expired) {
    store.del("fl_session");
    S.token = null;
    startJoin();
    if (expired) joinError("Please sign in again.");
  }

  // ---------- labelling ----------
  function startLabel(info) {
    S.info = info;
    S.viewIdx = -1;
    S.swapped = false;
    show("label");
    $("set-name").textContent = info.set.name;
    $("alias").textContent = info.alias + (info.set.blind ? " · blind set" : "");
    const box = $("classes");
    box.innerHTML = "";
    box.classList.toggle("many", info.classes.length > 6);
    info.classes.forEach((c, i) => {
      const b = document.createElement("button");
      b.className = "cls";
      b.dataset.label = c.name;
      b.innerHTML = `<span class="sw"></span><span class="nm"></span>${i < 10 ? `<span class="key">${(i + 1) % 10}</span>` : ""}`;
      b.querySelector(".sw").style.background = c.color;
      b.querySelector(".nm").textContent = c.name;
      b.onclick = () => tag(c.name, b);
      box.appendChild(b);
    });
    $("unsure-btn").dataset.label = info.special.unsure;
    $("none-btn").dataset.label = info.special.none;
    nextItem();
    loadHistory();
  }

  async function nextItem() {
    try {
      const st = (await flushOutbox()) || await api(`${S.setId}/next`);
      applyState(st);
    } catch (e) { handleError(e); }
  }

  function handleError(e) {
    if (e.status === 401) return signOut(true);
    if (e.status === 0 || e.status >= 500) return goOffline();
    if (e.status === 409 && /locked|closed/i.test(e.message)) {
      $("pause-title").textContent = "Set closed";
      $("pause-text").textContent = e.message;
      $("resume-btn").hidden = true;
      show("pause");
      return;
    }
    toast(e.message);
  }

  function applyState(st) {
    S.progress = st.progress;
    renderProgress();
    S.current = st.item;
    if (S.viewIdx === -1) {
      if (!st.item) return showDone();
      showItem(st.item);
    }
  }

  function renderProgress() {
    const p = S.progress;
    if (!p) return;
    $("mine").textContent = p.mine.toLocaleString();
    $("team-done").textContent = p.done.toLocaleString();
    $("team-total").textContent = p.total.toLocaleString();
    const pct = p.total ? Math.floor((100 * p.done) / p.total) : 0;
    $("team-pct").textContent = pct;
    $("bar-fill").style.width = `${pct}%`;
    $("pause-mine").textContent = p.mine.toLocaleString();
  }

  function showDone() {
    $("pause-title").textContent = "All done for now";
    $("pause-text").textContent = "There is nothing left for you in this set. Thank you! Choose another set, or tap Continue later to check whether more came free.";
    $("resume-btn").hidden = false;
    show("pause");
  }

  function preload(src) {
    return new Promise((res) => { const i = new Image(); i.onload = i.onerror = () => res(); i.src = src; });
  }

  async function showItem(item) {
    $("loading").hidden = false;
    const p = img(item.patch), c = img(item.context);
    await Promise.all([preload(p), preload(c)]);
    S.shownItem = item;
    renderViews();
    $("loading").hidden = true;
    S.shownAt = performance.now();
    const cur = S.viewIdx === -1 ? null : S.history[S.viewIdx].label;
    $("edit-banner").hidden = S.viewIdx === -1;
    layoutBoxes();
    $("edit-current").textContent = labelName(cur);
    for (const b of document.querySelectorAll(".cls, #unsure-btn, #none-btn")) {
      b.classList.toggle("current", cur !== null && b.dataset.label === cur);
    }
    $("back-btn").disabled = S.viewIdx + 1 >= S.history.length;
    renderHistory();
    if (!T.open && !store.get(TOUR_KEY)) setTimeout(startTour, 300);
  }

  function labelName(l) {
    if (!S.info || l === null || l === undefined) return "";
    if (l === S.info.special.unsure) return "Unsure";
    if (l === S.info.special.none) return "Mixed / none";
    return l;
  }

  function renderViews() {
    const it = S.shownItem;
    if (!it) return;
    const big = S.swapped ? it.context : it.patch;
    const small = S.swapped ? it.patch : it.context;
    $("main-img").src = img(big);
    $("inset-img").src = img(small);
    $("view-tag").textContent = S.swapped ? `Zoomed out (${Math.round(S.info.set.patch_m * S.info.set.context_factor)} m)` : `Patch (${S.info.set.patch_m} m)`;
    $("cross").hidden = S.swapped;
    layoutBoxes();
  }

  function sizeStage() {
    const stage = $("stage");
    if (window.innerWidth >= 900) {
      const col = stage.parentElement;
      let avail = col.clientHeight - 32 - $("history").offsetHeight - 8;
      if (!$("edit-banner").hidden) avail -= $("edit-banner").offsetHeight + 8;
      const side = Math.max(200, Math.min(col.clientWidth - 20, avail));
      stage.style.width = stage.style.height = `${side}px`;
    } else {
      // Phone: the image takes what is left once the buttons fit, so tagging needs no scrolling.
      let avail = window.innerHeight - document.querySelector(".topbar").offsetHeight - 4
        - document.querySelector(".controls").offsetHeight - $("history").offsetHeight - 20;
      if (!$("edit-banner").hidden) avail -= $("edit-banner").offsetHeight + 8;
      const side = Math.min(window.innerWidth - 32, Math.max(220, avail));
      stage.style.width = stage.style.height = `${side}px`;
    }
    stage.style.setProperty("--cross", `${Math.round(Math.max(30, stage.clientWidth * 0.07))}px`);
  }

  function layoutBoxes() {
    sizeStage();
    const stage = $("stage");
    const W = stage.clientWidth, H = stage.clientHeight;
    const side = Math.min(W, H);
    const f = 1 / (S.info ? S.info.set.context_factor : 6);
    const box = $("box");
    box.hidden = !S.swapped;
    if (S.swapped) {
      const s = side * f;
      Object.assign(box.style, { width: `${s}px`, height: `${s}px`, left: `${(W - s) / 2}px`, top: `${(H - s) / 2}px` });
    }
    const ib = $("inset-box");
    ib.hidden = S.swapped;
    const pct = 100 * f;
    Object.assign(ib.style, { width: `${pct}%`, height: `${pct}%`, left: `${(100 - pct) / 2}%`, top: `${(100 - pct) / 2}%` });
  }

  async function tag(label, btn) {
    if (S.busy || !S.shownItem) return;
    S.busy = true;
    if (btn) { btn.classList.add("flash"); setTimeout(() => btn.classList.remove("flash"), 250); }
    const ms = Math.round(performance.now() - S.shownAt);
    const t = { item_id: S.shownItem.item_id, label, ms };
    const editing = S.viewIdx !== -1;
    setOutbox(outbox().concat([t]));
    try {
      const st = await flushOutbox();
      if (!st) {             // refused (someone else got it first): just move on
        S.viewIdx = -1;
        await nextItem();
        return;
      }
      if (editing) {
        S.history[S.viewIdx].label = label;
        toast(`Changed to ${labelName(label)}`);
        S.viewIdx = -1;
      } else {
        S.history.unshift({ item_id: t.item_id, label, patch: S.shownItem.patch, context: S.shownItem.context });
      }
      applyState(st);
    } catch (e) {
      handleError(e);
    } finally {
      S.busy = false;
    }
  }

  async function loadHistory() {
    try {
      S.history = (await api(`${S.setId}/history?limit=200`)).history;
      renderHistory();
      $("back-btn").disabled = S.viewIdx + 1 >= S.history.length;
    } catch (e) { /* not essential */ }
  }

  function renderHistory() {
    const h = $("history");
    h.innerHTML = "";
    h.hidden = !S.history.length;
    const colors = Object.fromEntries((S.info ? S.info.classes : []).map((c) => [c.name, c.color]));
    S.history.slice(0, 12).forEach((it, i) => {
      const b = document.createElement("button");
      b.className = "hist" + (i === S.viewIdx ? " active" : "");
      b.title = labelName(it.label);
      b.innerHTML = `<img alt=""><span class="dot"></span>`;
      b.querySelector("img").src = img(it.patch);
      b.querySelector(".dot").style.background = colors[it.label] || "#8a8f98";
      b.onclick = () => { S.viewIdx = i; S.swapped = false; showItem(S.history[i]); };
      h.appendChild(b);
    });
  }

  function back() {
    if (S.viewIdx + 1 >= S.history.length) return;
    S.viewIdx += 1;
    S.swapped = false;
    showItem(S.history[S.viewIdx]);
  }
  function returnToCurrent() {
    S.viewIdx = -1;
    S.swapped = false;
    if (S.current) showItem(S.current); else showDone();
  }

  let toastTimer = null;
  function toast(msg) {
    const t = $("toast");
    t.textContent = msg;
    t.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.hidden = true; }, 2200);
  }

  // ---------- tour ----------
  const TOUR_KEY = "fl_tour_done";
  const T = { i: 0, open: false };
  function tourSteps() {
    const m = S.info ? S.info.set.patch_m : 10;
    const wide = window.innerWidth >= 900;
    return [
      { el: "#stage", title: "The patch",
        text: `This is the ${m} m square around one point. Decide what covers the spot under the crosshair.` },
      { el: "#inset", title: "Zoomed-out view",
        text: "The wider area, with the patch outlined in white. Tap it to swap the two views when you need context." },
      { el: "#classes", title: "Tag it",
        text: "Tap the class under the crosshair. It is saved on the host PC at once and the next patch appears." +
              (wide ? " On a keyboard, the number keys work too." : "") },
      { el: ".row3", title: "Not sure?",
        text: "Tap Unsure if you cannot tell, or Mixed / none if the spot is a mix or fits no class. An honest Unsure is better than a guess." },
      { el: "#back-btn", title: "Fix a mistake",
        text: "Back reopens your earlier tags (so does tapping a thumbnail under the image). Tap the right class to change it." },
      { el: ".counts", title: "Your progress",
        text: "How many you have tagged, and how far the whole team is." },
      { el: "#pause-btn", title: "Pause any time",
        text: "Everything is already saved. Close the page whenever you like and continue later with the same name and PIN, on any device." },
    ];
  }

  function startTour() {
    if ($("label").hidden) return;
    T.i = 0;
    T.open = true;
    $("tour").hidden = false;
    renderTour();
  }
  function endTour() {
    T.open = false;
    $("tour").hidden = true;
    store.set(TOUR_KEY, true);
  }
  function renderTour() {
    const steps = tourSteps();
    const st = steps[T.i];
    const el = document.querySelector(st.el);
    if (el && el.scrollIntoView) el.scrollIntoView({ block: "nearest" });
    const r = el ? el.getBoundingClientRect() : { left: 0, top: 0, width: 0, height: 0, bottom: 0 };
    const pad = 6;
    Object.assign($("tour-spot").style, { left: `${r.left - pad}px`, top: `${r.top - pad}px`,
      width: `${r.width + 2 * pad}px`, height: `${r.height + 2 * pad}px` });
    $("tour-step").textContent = `${T.i + 1} of ${steps.length}`;
    $("tour-title").textContent = st.title;
    $("tour-text").textContent = st.text;
    $("tour-prev").hidden = T.i === 0;
    $("tour-next").textContent = T.i === steps.length - 1 ? "Start labelling" : "Next";
    // Card below the target when there is room, otherwise above it, otherwise over it.
    const card = $("tour-card");
    const ch = card.offsetHeight || 180;
    const H = window.innerHeight;
    let top;
    if (r.bottom + pad + 12 + ch <= H - 8) top = r.bottom + pad + 12;
    else if (r.top - pad - 12 - ch >= 8) top = r.top - pad - 12 - ch;
    else top = Math.max(8, (H - ch) / 2);
    card.style.top = `${top}px`;
    // Beside its target horizontally too (matters on wide screens).
    const W = window.innerWidth, cw = Math.min(400, W - 32);
    const left = Math.min(Math.max(16, r.left + r.width / 2 - cw / 2), W - cw - 16);
    Object.assign(card.style, { width: `${cw}px`, left: `${left}px`, right: "auto", margin: "0" });
  }
  function tourStep(d) {
    const n = tourSteps().length;
    if (T.i + d >= n) return endTour();
    T.i = Math.max(0, T.i + d);
    renderTour();
  }
  $("tour-next").onclick = () => tourStep(1);
  $("tour-prev").onclick = () => tourStep(-1);
  $("tour-skip").onclick = endTour;
  $("help-btn").onclick = startTour;
  window.addEventListener("resize", () => { if (T.open) renderTour(); });

  // ---------- wiring ----------
  $("inset").onclick = () => { S.swapped = !S.swapped; renderViews(); };
  $("back-btn").onclick = back;
  $("edit-return").onclick = returnToCurrent;
  $("unsure-btn").onclick = (e) => tag(S.info.special.unsure, e.currentTarget);
  $("none-btn").onclick = (e) => tag(S.info.special.none, e.currentTarget);
  $("pause-btn").onclick = () => { renderProgress(); $("pause-title").textContent = "Paused"; $("pause-text").textContent = "Your tags are saved on the host PC. You can close this page and continue later, in this or another set, with the same name and PIN."; $("resume-btn").hidden = false; show("pause"); };
  $("resume-btn").onclick = () => { show("label"); S.viewIdx = -1; nextItem(); };
  $("signout-btn").onclick = () => signOut(false);
  window.addEventListener("resize", layoutBoxes);

  document.addEventListener("keydown", (e) => {
    if (T.open) {
      if (e.key === "Escape") endTour();
      else if (e.key === "ArrowRight" || e.key === "Enter") { e.preventDefault(); tourStep(1); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); tourStep(-1); }
      return;
    }
    if ($("label").hidden || e.target.tagName === "INPUT" || e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key;
    if (/^[0-9]$/.test(k)) {
      const i = k === "0" ? 9 : Number(k) - 1;
      const b = $("classes").children[i];
      if (b) { e.preventDefault(); b.click(); }
    } else if (k === "u" || k === "U") { $("unsure-btn").click(); }
    else if (k === "n" || k === "N") { $("none-btn").click(); }
    else if (k === " ") { e.preventDefault(); $("inset").click(); }
    else if (k === "ArrowLeft" || k === "Backspace") { e.preventDefault(); back(); }
    else if (k === "ArrowRight" || k === "Escape") { if (S.viewIdx !== -1) { e.preventDefault(); returnToCurrent(); } }
  });

  // ---------- start ----------
  (async () => {
    const saved = store.get("fl_session");
    if (saved && KEY) {
      S.token = saved.token;
      if (saved.setId) {
        S.setId = saved.setId;
        try {
          const info = await api(`${S.setId}/me`);
          return startLabel(info);
        } catch (e) {
          if (e.status === 401) S.token = null;
          S.setId = null;
        }
      }
    }
    startJoin();
  })();
})();
