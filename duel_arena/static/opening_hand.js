// 初手の指定 (2026-12-27, user: 動画（ADS を参考に作られた別サイト）の使えそうな部分を参考に). In 新規対局: tap a card of the deck list to put it into
// the opening hand, × to take it out, fill the rest at random. 検討 / 観戦 only (the server refuses it in 練習 / 対戦, whose
// games become training records). New games draw normally (fixture_draw_count=1); legacy replays without that field stay 0.
const OH_MAX = 5;
const openingHands = (() => {
  const picks = { 0: [], 1: [] };
  const decks = new Map(); // deck_id -> [{code, name, count}]
  let seat = 0;
  let drawn = 0; // a late deck list must not overwrite a newer render

  const deckId = (s) => el(`ngDeck${s}`).value;
  const allowed = () => ["review", "spectate"].includes(el("ngMode").value);
  const rest = (list, s) => {
    const left = new Map(list.map((c) => [c.code, c.count]));
    for (const c of picks[s]) left.set(c, (left.get(c) || 0) - 1);
    return left;
  };

  async function deckList(id) {
    if (!decks.has(id)) {
      const res = await fetch(`/api/deck?deck_id=${encodeURIComponent(id)}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      decks.set(id, data.decks[0].main);
    }
    return decks.get(id);
  }

  function summary() {
    const n = [0, 1].map((s) => picks[s].length);
    el("ngHandsSummary").textContent = !n[0] && !n[1] ? "指定なし（ランダム）"
      : `先攻 ${n[0] ? n[0] + "枚" : "ランダム"} ／ 後攻 ${n[1] ? n[1] + "枚" : "ランダム"}${allowed() ? "" : "（このモードでは使いません）"}`;
  }

  async function render() {
    summary();
    const ok = allowed();
    el("ngHandsNeedMode").classList.toggle("hidden", ok);
    el("ngHandsBody").classList.toggle("hidden", !ok);
    if (!ok || !el("ngHands").open) return;
    const token = ++drawn;
    let list;
    try { list = await deckList(deckId(seat)); } catch (e) { showError(e.message); return; }
    if (token !== drawn) return;
    const left = rest(list, seat);
    const byCode = new Map(list.map((c) => [c.code, c]));
    for (const s of [0, 1]) {
      const tab = el(`ngHandTab${s}`);
      tab.classList.toggle("active", s === seat);
      tab.setAttribute("aria-pressed", String(s === seat));
      tab.querySelector(".oh-n").textContent = picks[s].length ? `${picks[s].length}/${OH_MAX}` : "ランダム";
    }
    const slots = el("ngHandSlots");
    slots.innerHTML = "";
    for (let i = 0; i < OH_MAX; i++) {
      const code = picks[seat][i];
      const b = document.createElement("button");
      b.type = "button";
      b.className = "oh-slot" + (code ? " filled" : "");
      b.disabled = !code;
      if (code) {
        const name = byCode.get(code)?.name || "";
        b.title = `${name}（押すと外す）`;
        b.setAttribute("aria-label", `${name}を外す`);
        b.innerHTML = `<img src="/card-images/${code}.jpg" alt=""><span class="oh-name">${escapeHtml(name)}</span><span class="oh-x">✕</span>`;
        b.querySelector("img").addEventListener("error", (ev) => ev.target.remove());
        b.addEventListener("click", () => { picks[seat].splice(i, 1); render(); });
      } else b.textContent = "＋";
      slots.appendChild(b);
    }
    el("ngHandClear").disabled = !picks[seat].length;
    el("ngHandFill").disabled = picks[seat].length >= OH_MAX;
    const box = el("ngHandCards");
    const top = box.scrollTop;
    box.innerHTML = "";
    for (const c of list) {
      const n = left.get(c.code);
      const b = document.createElement("button");
      b.type = "button";
      b.className = "oh-card";
      b.disabled = n <= 0 || picks[seat].length >= OH_MAX;
      b.innerHTML = `<img src="/card-images/${c.code}.jpg" alt="" loading="lazy"><span class="oh-name">${escapeHtml(c.name)}</span><span class="oh-left">${n}</span>`;
      b.querySelector("img").addEventListener("error", (ev) => ev.target.remove());
      b.title = `${c.name}（残り${n}枚）`;
      b.addEventListener("click", () => { picks[seat].push(c.code); render(); });
      box.appendChild(b);
    }
    box.scrollTop = top;
  }

  function init() {
    for (const s of [0, 1]) {
      el(`ngHandTab${s}`).addEventListener("click", () => { seat = s; el("ngHandCards").scrollTop = 0; render(); });
      el(`ngDeck${s}`).addEventListener("change", () => { picks[s] = []; render(); });
    }
    el("ngHands").addEventListener("toggle", render);
    el("ngMode").addEventListener("change", render);
    el("ngHandsUseReview").addEventListener("click", () => {
      el("ngMode").value = "review";
      el("ngMode").dispatchEvent(new Event("change"));
    });
    el("ngHandClear").addEventListener("click", () => { picks[seat] = []; render(); });
    el("ngHandFill").addEventListener("click", async () => {
      const s = seat;
      let list;
      try { list = await deckList(deckId(s)); } catch (e) { showError(e.message); return; }
      const pool = [...rest(list, s)].flatMap(([code, n]) => Array(Math.max(0, n)).fill(code));
      while (picks[s].length < OH_MAX && pool.length) picks[s].push(pool.splice(Math.floor(Math.random() * pool.length), 1)[0]);
      render();
    });
  }

  return {
    init, render,
    get: () => (allowed() ? { hand0: [...picks[0]], hand1: [...picks[1]] } : {}),
    set: (h0, h1) => { picks[0] = [...(h0 || [])]; picks[1] = [...(h1 || [])]; render(); },
    swap: () => { [picks[0], picks[1]] = [picks[1], picks[0]]; render(); },
  };
})();
