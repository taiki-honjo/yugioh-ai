/* Duel Arena Frontend (Phases 1-3) */
const el = (id) => document.getElementById(id);

const MODE_LABELS = {
  match: "対戦",
  practice: "練習",
  spectate: "観戦",
  review: "検討",
};

let catalog = [];
let currentState = null;
let lastSessionId = null;
let autoPlay = false;
let autoTimer = null;
let practiceAiTimer = null;
let cutinClearTimer = null;
let lastCutinStepIndex = -1;
let chainPromptOff = false;
try {
  chainPromptOff = localStorage.getItem("ygo_arena_chain_off") === "1";
} catch {}
let skipChainUntilTurn = null; // { sessionId, turnCount }: "このターンは聞かない"
let busy = false;

let replayPlay = false; // review lock: ▶ 再生 walks the recorded branch (jump +1), no new moves
let replayTimer = null;
let lockSessionId = null;

function stopReplay() {
  replayPlay = false;
  clearTimeout(replayTimer);
  replayTimer = null;
}

async function stepReplay() {
  if (!replayPlay || !currentState) return;
  const total = currentState.branch_total_steps ?? currentState.total_history ?? 0;
  if (currentState.step_count >= total) {
    stopReplay();
    render(currentState);
    return;
  }
  await jumpToStep(currentState.step_count + 1, true);
  if (replayPlay) replayTimer = setTimeout(stepReplay, Math.max(400, getAiDelayMs(currentState)));
}

function clearAllAiTimers() {
  clearTimeout(autoTimer);
  clearTimeout(practiceAiTimer);
  autoTimer = null;
  practiceAiTimer = null;
}

function isTurnSkipActive(state = currentState) {
  return !!(
    skipChainUntilTurn &&
    state &&
    skipChainUntilTurn.sessionId === state.session_id &&
    skipChainUntilTurn.turnCount === state.turn_count
  );
}

function skipChainThisTurn(state, cancelAct) {
  if (!state) return;
  skipChainUntilTurn = { sessionId: state.session_id, turnCount: state.turn_count };
  updateChainToggleUI();
  if (cancelAct) doStep(cancelAct.index, true);
}

function updateChainToggleUI() {
  const btn = el("btnChainToggle");
  if (!btn) return;
  if (isTurnSkipActive()) {
    btn.classList.remove("btn-chain-on");
    btn.classList.add("btn-chain-off");
    btn.textContent = "このターン省略中";
  } else if (chainPromptOff) {
    btn.classList.remove("btn-chain-on");
    btn.classList.add("btn-chain-off");
    btn.textContent = "手札･場チェーン: OFF";
  } else {
    btn.classList.remove("btn-chain-off");
    btn.classList.add("btn-chain-on");
    btn.textContent = "チェーン: ON";
  }
}

let noAutoPassVersion = null; // 2026-12-05: state_version reached by 「一手戻す」 (no auto-pass there)

function getSkippableChainCancelAction(state) {
  if (!state || state.done || state.to_play_ctrl !== "human") return null;
  const turnSkip = isTurnSkipActive(state);
  if (!chainPromptOff && !turnSkip) return null;
  // 2026-12-05 (「対戦中にまきもどせない」): the position just reached by 「一手戻す」 is always asked, never passed again
  if (noAutoPassVersion !== null && state.state_version === noAutoPassVersion) return null;
  if (state.message !== "select_chain") return null;
  // a chain is being built (own link to add to, or the opponent's to answer): always asked (user report 2026-11-19:
  // 「チェーンが勝手に処理されて組むことができない」). OFF / turn-skip only skips empty-chain prompts.
  if (state.chain && state.chain.length > 0) return null;
  const actions = state.actions || [];
  const cancelAct = actions.find((a) => a.act === "Cancel");
  if (!cancelAct) return null;
  if (turnSkip) return cancelAct;
  // phase windows (相手のメインフェイズ終了時 / バトルフェイズ終了時 ...) are always asked unless turn-skip is set
  if (state.chain_timing && state.chain_timing.phase_window) return null;
  const nonCancel = actions.filter((a) => a.act !== "Cancel");
  if (!nonCancel.length) return null;
  const allHandOrField = nonCancel.every(
    (a) => a.spec_coord && ["hand", "mzone", "szone"].includes(a.spec_coord.zone)
  );
  return allHandOrField ? cancelAct : null;
}

function mountArenaExtras(host) {
  host.classList.add("arena-board-host");
  if (!el("arenaEventBar")) {
    const evBar = document.createElement("div");
    evBar.id = "arenaEventBar";
    evBar.className = "arena-event-bar";
    evBar.innerHTML = `<div id="arenaLastMove" class="arena-last-move"><span class="lm-label">直前の動き</span><span class="lm-text">—</span></div>`;
    const topHand = el("topHand");
    if (topHand && topHand.parentNode) {
      topHand.parentNode.insertBefore(evBar, topHand.nextSibling);
    } else {
      host.prepend(evBar);
    }
  }

  if (!el("arenaChainBar")) {
    const chainBar = document.createElement("div");
    chainBar.id = "arenaChainBar";
    chainBar.className = "arena-chain-bar idle";
    const bottomHand = el("bottomHand");
    if (bottomHand && bottomHand.parentNode) {
      bottomHand.parentNode.insertBefore(chainBar, bottomHand);
    } else {
      host.appendChild(chainBar);
    }
  }

  // 2026-12-27 (user's reference video): the own EX deck always lies open under the hand; usable cards glow there
  if (!el("selfExtra")) {
    const ex = document.createElement("div");
    ex.id = "selfExtra";
    ex.className = "self-extra";
    ex.innerHTML = `<span class="self-extra-label">EX <strong id="selfExtraCount">0</strong></span><div class="self-extra-cards" id="selfExtraCards"></div>`;
    el("bottomHand").after(ex);
  }

  const grid = el("duelGrid");
  if (!grid || el("oppGraveBox")) return;

  const makeBox = (id, title, countId, stripId, cls, who, zoneKey) => {
    const box = document.createElement("div");
    box.id = id;
    box.className = `arena-pile-box ${cls}`;
    box.dataset.who = who;
    box.dataset.zoneKey = zoneKey;
    box.innerHTML = `
      <div class="arena-pile-header">
        <span><span class="pile-who">${title.split(" ")[0]} </span>${title.split(" ")[1]} (<strong id="${countId}">0</strong>)</span>
        <span class="arena-pile-expand">一覧</span>
      </div>
      <div class="arena-pile-cards" id="${stripId}"></div>
    `;
    return box;
  };

  grid.append(
    makeBox("oppGraveBox", "相手 墓地", "oppGraveCount", "oppGraveStrip", "pile-grave", "top", "grave"),
    makeBox("oppRemovedBox", "相手 除外", "oppRemovedCount", "oppRemovedStrip", "pile-removed", "top", "removed"),
    makeBox("selfGraveBox", "自分 墓地", "selfGraveCount", "selfGraveStrip", "pile-grave", "bottom", "grave"),
    makeBox("selfRemovedBox", "自分 除外", "selfRemovedCount", "selfRemovedStrip", "pile-removed", "bottom", "removed")
  );
}

function renderArenaSideZones(state) {
  const bottomSeat = state.viewer;
  const topSeat = 1 - bottomSeat;
  const actions = state.actions || [];
  const showHint = !!state.show_hint;

  const specs = [
    { box: "oppGraveBox", count: "oppGraveCount", strip: "oppGraveStrip", seat: topSeat, zone: "grave", title: "相手 墓地" },
    { box: "oppRemovedBox", count: "oppRemovedCount", strip: "oppRemovedStrip", seat: topSeat, zone: "removed", title: "相手 除外" },
    { box: "selfGraveBox", count: "selfGraveCount", strip: "selfGraveStrip", seat: bottomSeat, zone: "grave", title: "自分 墓地" },
    { box: "selfRemovedBox", count: "selfRemovedCount", strip: "selfRemovedStrip", seat: bottomSeat, zone: "removed", title: "自分 除外" },
  ];

  for (const sp of specs) {
    const box = el(sp.box);
    const strip = el(sp.strip);
    const cntEl = el(sp.count);
    if (!box || !strip || !cntEl) continue;

    const pData = state.players[String(sp.seat)];
    const cardsList = pData ? pData[sp.zone] || [] : [];
    const zoneActs = findActionsForCoord(actions, sp.seat, sp.zone);
    cntEl.textContent = String(cardsList.length);
    box.classList.toggle("pile-actionable", zoneActs.length > 0 && canHumanOrReviewAct());
    box.onclick = () => openPileModal(`${sp.title} (${cardsList.length}枚)`, cardsList, zoneActs, showHint);

    strip.innerHTML = "";
    if (!cardsList.length) {
      const empty = document.createElement("span");
      empty.className = "arena-pile-empty";
      empty.textContent = "なし";
      strip.appendChild(empty);
      continue;
    }
    for (const c of cardsList) {
      const cActs = zoneActs.filter((a) => a.spec_coord && a.spec_coord.slot === c.sequence);
      strip.appendChild(createCardTile(c, cActs, showHint));
    }
    strip.scrollTop = strip.scrollHeight; // the newest card is the last one
  }
}

function renderSelfExtra(state) {
  const box = el("selfExtraCards");
  if (!box) return;
  const cards = state.players[String(state.viewer)].extra || [];
  const acts = findActionsForCoord(state.actions || [], state.viewer, "extra");
  el("selfExtraCount").textContent = String(cards.length);
  box.style.setProperty("--n", String(Math.max(2, cards.length)));
  box.innerHTML = "";
  for (const c of cards) box.appendChild(createCardTile(c, acts.filter((a) => a.spec_coord.slot === c.sequence), !!state.show_hint));
}

function renderEventBar(state) {
  const pop = state.reveal_popup;
  if (pop && pop.id !== lastRevealPopupId) {
    lastRevealPopupId = pop.id;
    showRevealToast(pop);
  }

  const line = el("arenaLastMove");
  if (!line) return;

  const evs = (state.recent_events || []).filter((e) => isOpponentEvent(e, state));
  const label = state.mode === "spectate" ? "直前の動き" : "相手の動き";

  if (evs.length > 0) {
    // Prefer the latest event (or latest important event) so the single-line bar stays informative without shifting the board.
    const picked = [...evs].reverse().find((e) => e.important) || evs[evs.length - 1];
    const extraCount = evs.length - 1;
    const allTitle = evs.map((e) => `${e.text}${e.source ? `（${e.source}）` : ""}`).join("\n");
    line.className = `arena-last-move has-event${picked.important ? " important" : ""}`;
    line.title = allTitle;
    line.innerHTML = `<span class="lm-label">${label}</span>${eventLineHtml(picked)}` +
      (extraCount > 0 ? `<span class="lm-more">他${extraCount}件</span>` : "") +
      (picked.cards ? `<button type="button" class="lm-open">一覧</button>` : "");
    const openBtn = line.querySelector(".lm-open");
    if (openBtn) openBtn.addEventListener("click", (ev) => { ev.stopPropagation(); openRevealedCards(picked); });
    return;
  }

  const hist = state.history || [];
  const lastH = hist.length ? hist[hist.length - 1] : null;
  const oppActMap = {
    Activate: "効果発動",
    Summon: "通常召喚",
    SpSummon: "特殊召喚",
    FlipSummon: "反転召喚",
    Attack: "攻撃宣言",
    DirectAttack: "直接攻撃",
  };
  if (lastH && lastH.to_play !== state.viewer && !lastH.secret_masked && lastH.code > 0 && oppActMap[lastH.act]) {
    line.className = "arena-last-move has-event important";
    line.title = lastH.label || "";
    const thumb = `<img class="ev-thumb" src="/card-images/${lastH.code}.jpg" alt="" onerror="this.style.display='none'" />`;
    line.innerHTML = `<span class="lm-label">${label}</span>${thumb}<span class="lm-text">${oppActMap[lastH.act]}：「${escapeHtml(lastH.card_name)}」</span>`;
    return;
  }

  line.className = "arena-last-move";
  line.title = "";
  line.innerHTML = `<span class="lm-label">${label}</span><span class="lm-text muted">—</span>`;
}

// Public card movements since the viewer's last own decision (searches, sets, reveals, cards sent / banished ...).
// The server decides what may be named (search effects show the card; face-down sets stay hidden).
function isOpponentEvent(e, state) {
  if (state.mode === "spectate") return true;
  return e.seat !== state.viewer || (e.src_seat !== null && e.src_seat !== undefined && e.src_seat !== state.viewer);
}

function eventLineHtml(e) {
  const img = e.code ? `<img class="ev-thumb" src="/card-images/${e.code}.jpg" alt="" onerror="this.style.display='none'" />` : `<span class="ev-thumb ev-thumb-back"></span>`;
  const src = e.source ? `<span class="ev-src">${escapeHtml(e.source)}</span>` : "";
  return `${img}<span class="ev-text">${escapeHtml(e.text)}${src}</span>`;
}

// Cards the engine showed to the viewer (キラーチューン・ロタリー: the opponent's hand, キュー: their deck top,
// クラックル: their EX deck ...): open them once as a card list; feed / history lines reopen it.
let lastRevealPopupId = null;
function openRevealedCards(e) {
  if (e && e.cards && e.cards.length && typeof openPileModal === "function") {
    openPileModal(e.cards_title || e.title || "確認したカード", e.cards, [], false);
  }
}

// Revealed cards used to open the card list window, which had to be closed with × every time (user 2026-12-02:
// カードを手札に加えた時のUI…毎回×押すの面倒くさい — キラーチューン・ロタリー's hand check + search, the opponent's
// 「手札の…を公開」). Now a notice over the board that never blocks clicks:
//   peek  (your own effect looked at their hand / deck top / EX): stays until your next click (the click still works);
//   toast (the opponent showed you a card): disappears after ~3 s, or at your next click.
// 「相手の動き」 / history lines still open the full card list.
let revealToastTimer = null;
function hideRevealToast() {
  const t = el("revealToast");
  if (!t || t.classList.contains("hidden")) return;
  clearTimeout(revealToastTimer);
  t.classList.add("fading");
  revealToastTimer = setTimeout(() => t.classList.add("hidden"), 300);
}
document.addEventListener("pointerdown", () => {
  const t = el("revealToast");
  if (t && Date.now() - (t._shownAt || 0) > 250) hideRevealToast();
}, true);
function showRevealToast(pop) {
  let t = el("revealToast");
  if (!t) {
    t = document.createElement("div");
    t.id = "revealToast";
    t.className = "reveal-toast hidden";
    document.body.appendChild(t);
  }
  const peek = pop.style === "peek";
  const cards = (pop.cards || []).slice(0, peek ? 10 : 5);
  t.innerHTML = `<div class="rt-cards">${cards.map((c) =>
    `<div class="rt-card"><img src="/card-images/${c.code}.jpg" alt="" onerror="this.remove()"><span>${escapeHtml(c.name)}</span></div>`).join("")}</div>
    <div class="rt-text">${escapeHtml(peek ? (pop.title || "") : (pop.text || pop.title || ""))}</div>
    ${peek ? '<div class="rt-hint">どこかをクリックすると閉じます（「相手の動き」からもう一度見られます）</div>' : ""}`;
  t.className = `reveal-toast ${peek ? "peek" : "toast"}`;
  t._shownAt = Date.now();
  clearTimeout(revealToastTimer);
  if (!peek) revealToastTimer = setTimeout(hideRevealToast, 3000);
}

// 「デッキ」 view (review 2026-12-03: デッキレシピ／残りデッキ内容を確認する画面がない): the deck list with how many
// copies are still in the deck (main: list minus your cards in hand / field / GY / banished; EX: what is left there).
async function openDeckView(deckId = null) {
  if (!currentState && !deckId) return;
  let data;
  try {
    data = await api(deckId ? `/api/deck?deck_id=${encodeURIComponent(deckId)}` : "/api/deck", "GET");
  } catch (e) {
    showError(e.message);
    return;
  }
  const st = currentState;
  const recipe = !!deckId;
  el("pileModalTitle").textContent = recipe ? "デッキ内容" : "デッキ内容（残り枚数）";
  el("pileModal").classList.toggle("over-dialog", recipe); // opened from 新規対局: must sit above that window
  const grid = el("pileModalGrid");
  grid.innerHTML = "";
  for (const d of data.decks || []) {
    const who = recipe ? "" : st.mode === "spectate" ? (d.seat === 0 ? "先攻：" : "後攻：") : (d.seat === st.viewer ? "自分：" : "相手：");
    for (const [sec, list, total, leftTotal] of [["メインデッキ", d.main, d.main_total, d.main_left], ["EXデッキ", d.extra, d.extra_total, d.extra_left]]) {
      const h = document.createElement("div");
      h.className = "deck-view-head";
      h.textContent = recipe ? `${d.deck_name} ${sec}（${total}枚）` : `${who}${d.deck_name} ${sec}（${total}枚・残り${leftTotal}枚）`;
      grid.appendChild(h);
      for (const c of list) {
        const rest = c.left ?? c.count;
        const tile = createCardTile(c, [], false);
        tile.classList.toggle("deck-used-up", rest === 0);
        const b = document.createElement("div");
        b.className = "deck-count-badge";
        b.textContent = recipe ? `×${c.count}` : `${rest}/${c.count}`;
        b.title = recipe ? `採用${c.count}枚` : `デッキに残り${rest}枚（採用${c.count}枚）`;
        tile.appendChild(b);
        grid.appendChild(tile);
      }
    }
  }
  if (!(data.decks || []).length) grid.innerHTML = `<div style="color:var(--muted);">表示できるデッキがありません。</div>`;
  el("pileModal").classList.remove("hidden");
}

// ---- review 2 (2026-12-03): rematch, settings carried over, surrender, other-tab notice ----
let noticeTimer = null;
let lastPauseSession = null;
function showNotice(msg) { // a notice that the next request does not clear (unlike the error bar)
  let n = el("tabNotice");
  if (!n) {
    n = document.createElement("div");
    n.id = "tabNotice";
    n.className = "tab-notice";
    n.addEventListener("click", () => n.classList.add("hidden"));
    document.body.appendChild(n);
  }
  n.textContent = msg;
  n.classList.remove("hidden");
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => n.classList.add("hidden"), 8000);
}

let lastGameCfg = null;   // the settings of the last game started from this tab
let expectSessionChange = false;

function cfgFromState(st) {
  if (!st || !st.players) return null;
  const p0 = st.players["0"], p1 = st.players["1"];
  const allAi = p0.ctrl !== "human" && p1.ctrl !== "human";
  const mode = st.mode === "review" ? (allAi ? "spectate" : "practice") : st.mode;
  return { mode,
           ctrl0: p0.ctrl, deck0: p0.deck_name, model0_id: p0.model_id,
           ctrl1: p1.ctrl, deck1: p1.deck_name, model1_id: p1.model_id, seed: "",
           use_position_adapter: st.use_position_adapter ?? true };
}

function prefillNewGame() {
  const cfg = lastGameCfg || cfgFromState(currentState);
  if (!cfg) return;
  const setSel = (id, v) => { const e = el(id); if (e && v && [...e.options].some((o) => o.value === v && !o.disabled)) e.value = v; };
  if (cfg.mode !== "review") setSel("ngMode", cfg.mode);
  setSel("ngDeck0", cfg.deck0); el("ngDeck0").resyncModels(cfg.model0_id);
  setSel("ngDeck1", cfg.deck1); el("ngDeck1").resyncModels(cfg.model1_id);
  setSel("ngModel0", cfg.model0_id); if (el("ngModel0").onchange) el("ngModel0").onchange();
  setSel("ngModel1", cfg.model1_id); if (el("ngModel1").onchange) el("ngModel1").onchange();
  setSel("ngCtrl0", cfg.ctrl0);
  setSel("ngCtrl1", cfg.ctrl1);
  if (cfg.use_position_adapter !== undefined) el("ngPosAdapter").checked = !!cfg.use_position_adapter;
  if ((cfg.hand0 || []).length || (cfg.hand1 || []).length) setSel("ngMode", cfg.mode);
  openingHands.set(cfg.hand0, cfg.hand1);
}

function confirmDiscardGame() {
  const st = currentState;
  if (!st || st.done || !(st.mode === "match" || st.mode === "practice") || !st.step_count) return true;
  return window.confirm("進行中の対局があります。終了して新しい対局を始めますか？（今の対局は途中までの記録になります）");
}

async function startNewGame(cfg) {
  stopAutoPlay();
  lastCutinStepIndex = -1;
  busy = true;
  setStatusText("対局準備中...");
  try {
    expectSessionChange = true;
    const state = await api("/api/new_game", "POST", { ...cfg, auto_advance_ai: false });
    lastGameCfg = { ...cfg, seed: "" };
    currentState = state;
  } catch (err) {
    expectSessionChange = false;
    showError(err.message);
  } finally {
    busy = false;
    if (currentState) {
      render(currentState);
      maybeScheduleFollowup(currentState);
    }
  }
}

async function doRematch() {
  const cfg = lastGameCfg || cfgFromState(currentState);
  if (!cfg || busy) return;
  await startNewGame({ ...cfg, seed: "" });
}

async function doSurrender() {
  if (!currentState || busy || currentState.done) return;
  if (!window.confirm("降参して対局を終了しますか？")) return;
  stopAutoPlay();
  clearAllAiTimers();
  busy = true;
  try {
    currentState = await api("/api/surrender", "POST", { state_version: currentState.state_version });
  } catch (err) {
    showError(err.message);
  } finally {
    busy = false;
    if (currentState) {
      render(currentState);
      maybeScheduleFollowup(currentState); // review 3: an error left the opponent AI stopped
    }
  }
}

// review 3: 「先攻・後攻を入れ替えて再戦」 — the same two decks / AIs with the seats swapped
function swappedCfg(cfg) {
  return { ...cfg, ctrl0: cfg.ctrl1, deck0: cfg.deck1, model0_id: cfg.model1_id,
           ctrl1: cfg.ctrl0, deck1: cfg.deck0, model1_id: cfg.model0_id, seed: "",
           hand0: cfg.hand1, hand1: cfg.hand0 };
}
async function doRematchSwapped() {
  const cfg = lastGameCfg || cfgFromState(currentState);
  if (!cfg || busy) return;
  await startNewGame(swappedCfg(cfg));
}
function swapNewGameSeats() {
  const v = (id) => el(id).value;
  const cur = { deck0: v("ngDeck0"), model0_id: v("ngModel0"), ctrl0: v("ngCtrl0"), deck1: v("ngDeck1"), model1_id: v("ngModel1"), ctrl1: v("ngCtrl1") };
  const setSel = (id, val) => { el(id).value = val; };
  setSel("ngDeck0", cur.deck1); el("ngDeck0").resyncModels(cur.model1_id); setSel("ngModel0", cur.model1_id);
  setSel("ngDeck1", cur.deck0); el("ngDeck1").resyncModels(cur.model0_id); setSel("ngModel1", cur.model0_id);
  el("ngModel0").onchange && el("ngModel0").onchange(); el("ngModel1").onchange && el("ngModel1").onchange();
  setSel("ngCtrl0", cur.ctrl1); setSel("ngCtrl1", cur.ctrl0);
  openingHands.swap();
  syncNewGameModalRules();
}

// review 3: pause the opponent AI (match / practice) to read the board during a long combo
let aiPaused = false;
function setAiPaused(v) {
  aiPaused = !!v;
  const b = el("btnAiPause");
  if (b) {
    b.textContent = aiPaused ? "▶ 相手AI再開" : "⏸ 相手AI一時停止";
    b.classList.toggle("btn-warn", aiPaused);
  }
  if (aiPaused) clearAllAiTimers();
  else if (currentState) maybeScheduleFollowup(currentState);
}

function renderEventFeed(state) {
  const feed = el("arenaEventFeed");
  if (!feed) return;
  const pop = state.reveal_popup;
  if (pop && pop.id !== lastRevealPopupId) {
    lastRevealPopupId = pop.id;
    showRevealToast(pop);
  }
  const evs = (state.recent_events || []).filter((e) => isOpponentEvent(e, state));
  if (!evs.length) {
    feed.classList.add("hidden");
    feed.innerHTML = "";
    return;
  }
  feed.classList.remove("hidden");
  feed.innerHTML = `<span class="ev-feed-title">${state.mode === "spectate" ? "直近の動き" : "相手の動き"}</span>`;
  for (const e of evs) {
    const row = document.createElement("div");
    row.className = `ev-line ${e.important ? "important" : ""} ${e.hidden ? "hidden-card" : ""} ${e.cards ? "clickable" : ""}`;
    row.innerHTML = eventLineHtml(e) + (e.cards ? `<span class="ev-open">一覧</span>` : "");
    if (e.cards) row.addEventListener("click", () => openRevealedCards(e));
    feed.appendChild(row);
  }
}

function showError(msg) {
  const bar = el("errorBar");
  if (!msg) {
    bar.classList.add("hidden");
    bar.textContent = "";
    return;
  }
  bar.textContent = "";
  const span = document.createElement("span");
  span.textContent = `エラー: ${msg}`;
  const closeBtn = document.createElement("button");
  closeBtn.className = "btn-icon";
  closeBtn.textContent = "✕";
  closeBtn.onclick = () => showError(null);
  bar.appendChild(span);
  bar.appendChild(closeBtn);
  bar.classList.remove("hidden");
}

function setStatusText(text) {
  el("duelStatusBadge").textContent = text;
}

async function api(path, method = "GET", body = null) {
  const opts = { method, headers: {} };
  if (body !== null) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  const data = await res.json();
  if (!res.ok) {
    if (res.status === 409 && data.latest_state) {
      render(data.latest_state);
    }
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  showError(null);
  return data;
}

function renderEvalPanel(state) {
  const ev = state.eval;
  const tag = el("evalModelTag");
  const persp = el("evalPerspectiveNote");
  const scoreText = el("evalScoreText");
  const bar = el("evalBarP0");
  const sub = el("evalSubNote");
  const candEl = el("candidatesList");

  const viewerRole =
    state.mode === "spectate"
      ? "観戦（全手札公開）"
      : state.players[String(state.viewer)].ctrl === "human"
      ? `あなた: ${state.viewer === 0 ? "先攻" : "後攻"}`
      : "AI視点";
  persp.textContent = `${viewerRole} / 符号: 先攻基準 (+が先攻有利・未補正・600尺度は参考値)`;

  if (state.done && state.end_info) {
    tag.textContent = "終局";
    const w = state.end_info.winner;
    bar.style.width = w === 0 ? "100%" : w === 1 ? "0%" : "50%";
    scoreText.textContent = `結果: ${state.end_info.label}`;
    const REASON_JA = { surrender: "降参", timeout: "時間上限", step_limit: "判断数上限", draw: "引き分け", engine_error: "エンジンエラー" };
    const er = state.end_info.end_reason;
    sub.textContent = er !== "normal_win" ? `終了理由: ${REASON_JA[er] || er}` : "";
    candEl.innerHTML = `<div style="color:var(--muted);padding:6px;font-size:11.5px;">対局終了（履歴・グラフをクリックして局面を振り返れます）</div>`;
    return;
  }

  if (!ev || !ev.available) {
    tag.textContent = ev?.status === "hidden_opponent_turn" ? "非公開保護" : "ヒントOFF";
    scoreText.textContent = ev?.status === "hidden_opponent_turn" ? "非表示（相手AI思考中）" : "非表示";
    bar.style.width = "50%";
    sub.textContent = ev?.stale_reason || "";
    candEl.innerHTML = `<div style="color:var(--muted);padding:6px;font-size:11.5px;">${escapeHtml(
      ev?.stale_reason || "ヒント表示OFFです。"
    )}</div>`;
    return;
  }

  tag.textContent = `${ev.model_id}${ev.is_stale ? " (前回)" : ""}`;
  const p0Pct = (ev.win_prob_p0 * 100).toFixed(1);
  const sc = ev.shogi_score_p0;
  const sideDesc = sc > 35 ? `先攻 +${sc}` : sc < -35 ? `後攻 +${Math.abs(sc)}` : `互角 (${sc >= 0 ? "+" : ""}${sc})`;
  scoreText.textContent = `${sideDesc} / 先攻目安 ${p0Pct}%`;
  bar.style.width = `${p0Pct}%`;

  const notes = [];
  if (ev.is_stale && ev.stale_reason) notes.push(ev.stale_reason);
  if (!ev.eval_valid) notes.push("⚠ モデル出力が非有限値のため評価を初期化しました");
  if (!ev.value_trained) notes.push("※このモデルのValueは未学習");
  if (ev.adapter_overrode && ev.adapter_note) {
    notes.push(`表示形式自動補正により推奨を変更 (${ev.adapter_note})`);
  }
  if (ev.guard_overrode) notes.push("自分の発動を無効にする手を避けて推奨を変更");
  sub.textContent = notes.join(" / ");

  const clickable = canHumanOrReviewAct();
  candEl.innerHTML = "";
  if (!ev.top_candidates || ev.top_candidates.length === 0) {
    candEl.innerHTML = `<div style="color:var(--muted);padding:6px;font-size:11.5px;">${
      ev.is_stale ? "相手AIの手番中のため候補は表示されません。" : "候補はありません。"
    }</div>`;
    return;
  }

  for (const c of ev.top_candidates) {
    const item = document.createElement("div");
    item.className = `cand-item ${c.is_ai_top ? "top" : ""} ${clickable ? "" : "disabled"}`;
    const pct = (c.prob * 100).toFixed(1);
    let badges = "";
    if (ev.adapter_overrode) {
      if (c.is_ai_top) badges += `<span class="cand-badge">補助推奨</span>`;
      if (c.is_raw_argmax) badges += `<span class="cand-badge raw">AI最有力</span>`;
    } else if (c.is_ai_top) {
      badges += `<span class="cand-badge">AI最有力</span>`;
    }
    item.innerHTML = `
      <div class="cand-fill" style="width:${pct}%"></div>
      <div class="cand-content">
        <span>${badges}${escapeHtml(c.label)}</span>
        <span class="cand-prob">${pct}%</span>
      </div>
    `;
    item.addEventListener("click", () => {
      if (clickable) doStep(c.index);
    });
    candEl.appendChild(item);
  }
}

function renderEvalGraph(state) {
  const svg = el("evalGraph");
  svg.innerHTML = "";
  const W = 360;
  const H = 140;
  const padX = 10;
  const padTop = 14;
  const padBot = 18;
  const plotH = H - padTop - padBot;

  const midY = padTop + plotH / 2;
  svg.insertAdjacentHTML("beforeend", `<rect x="0" y="${padTop}" width="${W}" height="${plotH / 2}" fill="rgba(59,130,246,0.06)" />`);
  svg.insertAdjacentHTML("beforeend", `<rect x="0" y="${midY}" width="${W}" height="${plotH / 2}" fill="rgba(239,68,68,0.06)" />`);
  svg.insertAdjacentHTML("beforeend", `<line x1="0" y1="${midY}" x2="${W}" y2="${midY}" stroke="#475569" stroke-dasharray="4 3" stroke-width="1" />`);

  if (!state.show_hint && !state.done) {
    svg.insertAdjacentHTML("beforeend", `<text x="${W / 2}" y="${midY + 4}" text-anchor="middle" fill="#64748b" font-size="11">ヒントOFF中はグラフ非表示</text>`);
    return;
  }

  const pts = state.eval_timeline || [];
  const endMarker = state.end_marker || state.future_end_marker || null;
  const endIsFuture = !state.end_marker && !!state.future_end_marker;
  if (pts.length === 0 && !endMarker) {
    svg.insertAdjacentHTML("beforeend", `<text x="${W / 2}" y="${midY + 4}" text-anchor="middle" fill="#64748b" font-size="11">判断を進めると推移グラフが描かれます</text>`);
    return;
  }

  const fut = state.future_timeline || [];
  const maxStep = Math.max(
    pts.length > 0 ? pts[pts.length - 1].step_index : 0,
    fut.length > 0 ? fut[fut.length - 1].step_index : 0,
    endMarker ? endMarker.step_index : 0,
    8
  );
  const toX = (stepIdx) => padX + (stepIdx / maxStep) * (W - padX * 2);
  const toY = (wp) => padTop + (1 - wp) * plotH;

  // Turn boundaries
  let prevTurn = null;
  for (const p of pts) {
    if (p.turn !== prevTurn && p.turn > 0) {
      prevTurn = p.turn;
      const tx = toX(p.step_index);
      svg.insertAdjacentHTML("beforeend", `<line x1="${tx.toFixed(1)}" y1="${padTop}" x2="${tx.toFixed(1)}" y2="${H - padBot}" stroke="#1e293b" stroke-width="1" />`);
      svg.insertAdjacentHTML("beforeend", `<text x="${(tx + 2).toFixed(1)}" y="${H - 5}" fill="#64748b" font-size="9">T${p.turn}</text>`);
    }
  }

  const seriesKey = (p) => (p.observer_seat !== undefined && p.observer_seat !== null ? p.observer_seat : (p.to_play ?? 0));
  const allPts = [...pts, ...fut];
  const seatsPresent = new Set(allPts.map(seriesKey));
  const splitBySeat = seatsPresent.size > 1;
  const seriesColors = { 0: "#60a5fa", 1: "#f87171" };

  if (splitBySeat) {
    const p0Name = state.players?.["0"]?.deck_name || "先攻";
    const p1Name = state.players?.["1"]?.deck_name || "後攻";
    svg.insertAdjacentHTML(
      "beforeend",
      `<g font-size="9" font-weight="600">` +
        `<line x1="10" y1="8" x2="22" y2="8" stroke="#60a5fa" stroke-width="2" />` +
        `<text x="25" y="11" fill="#93c5fd">先攻(${escapeHtml(p0Name).slice(0, 8)})</text>` +
        `<line x1="125" y1="8" x2="137" y2="8" stroke="#f87171" stroke-width="2" />` +
        `<text x="140" y="11" fill="#fca5a5">後攻(${escapeHtml(p1Name).slice(0, 8)})</text>` +
      `</g>`
    );
  }

  if (pts.length > 0) {
    const groups = splitBySeat ? [0, 1] : [null];
    for (const g of groups) {
      const gPts = g === null ? pts : pts.filter((p) => seriesKey(p) === g);
      if (gPts.length < 2) continue;
      const pathD = gPts
        .map((p, idx) => `${idx === 0 ? "M" : "L"} ${toX(p.step_index).toFixed(1)} ${toY(p.win_prob_p0).toFixed(1)}`)
        .join(" ");
      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("d", pathD);
      path.setAttribute("fill", "none");
      path.setAttribute("stroke", g === null ? "#60a5fa" : seriesColors[g] || "#60a5fa");
      path.setAttribute("stroke-width", "2");
      svg.appendChild(path);
    }

    pts.forEach((p, idx) => {
      const cx = toX(p.step_index);
      const cy = toY(p.win_prob_p0);
      const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      dot.setAttribute("cx", cx.toFixed(1));
      dot.setAttribute("cy", cy.toFixed(1));
      dot.setAttribute("r", idx === pts.length - 1 ? "4" : "2.8");
      dot.setAttribute("fill", seriesKey(p) === 0 ? "#93c5fd" : "#fca5a5");
      dot.setAttribute("stroke", "#0f172a");
      dot.setAttribute("stroke-width", "1");
      dot.style.cursor = state.can_jump ? "pointer" : "default";
      dot.addEventListener("mouseenter", () => {
        el("graphHoverInfo").textContent = `#${p.step_index} T${p.turn} (${p.model_id}) ${(p.win_prob_p0 * 100).toFixed(0)}% ${p.label}`;
      });
      dot.addEventListener("click", () => {
        if (state.can_jump) jumpToStep(p.step_index);
      });
      svg.appendChild(dot);
    });
  }

  // review 2: the rest of the recorded line after a rewind (dashed; click = jump there)
  if (fut.length > 0) {
    const groups = splitBySeat ? [0, 1] : [null];
    for (const g of groups) {
      const gFut = g === null ? fut : fut.filter((p) => seriesKey(p) === g);
      if (!gFut.length) continue;
      const prevPts = g === null ? pts : pts.filter((p) => seriesKey(p) === g);
      const all = prevPts.length ? [prevPts[prevPts.length - 1], ...gFut] : gFut;
      if (all.length >= 2) {
        const fpath = document.createElementNS("http://www.w3.org/2000/svg", "path");
        fpath.setAttribute("d", all.map((p, idx) => `${idx === 0 ? "M" : "L"} ${toX(p.step_index).toFixed(1)} ${toY(p.win_prob_p0).toFixed(1)}`).join(" "));
        fpath.setAttribute("fill", "none");
        fpath.setAttribute("stroke", g === null ? "#64748b" : g === 0 ? "rgba(96,165,250,0.55)" : "rgba(248,113,113,0.55)");
        fpath.setAttribute("stroke-width", "1.5");
        fpath.setAttribute("stroke-dasharray", "4 3");
        svg.appendChild(fpath);
      }
    }
    for (const p of fut) {
      const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      dot.setAttribute("cx", toX(p.step_index).toFixed(1));
      dot.setAttribute("cy", toY(p.win_prob_p0).toFixed(1));
      dot.setAttribute("r", "2.4");
      dot.setAttribute("fill", "#64748b");
      dot.style.cursor = state.can_jump ? "pointer" : "default";
      dot.addEventListener("mouseenter", () => {
        el("graphHoverInfo").textContent = `#${p.step_index} T${p.turn} ${(p.win_prob_p0 * 100).toFixed(0)}% ${p.label || ""}（この先）`;
      });
      dot.addEventListener("click", () => { if (state.can_jump) jumpToStep(p.step_index); });
      svg.appendChild(dot);
    }
  }

  // Dedicated terminal marker (not plotted as a +/-4000 prediction point)
  if (endMarker) {
    const ex = toX(endMarker.step_index);
    const ey = endMarker.winner === 0 ? padTop + 8 : endMarker.winner === 1 ? H - padBot - 8 : midY;
    const color = endIsFuture ? "#64748b" : endMarker.winner === 0 ? "#3b82f6" : endMarker.winner === 1 ? "#ef4444" : "#f59e0b";
    svg.insertAdjacentHTML("beforeend", `<line x1="${ex.toFixed(1)}" y1="${padTop}" x2="${ex.toFixed(1)}" y2="${H - padBot}" stroke="${color}" stroke-dasharray="3 2" stroke-width="1.5" />`);
    svg.insertAdjacentHTML("beforeend", `<polygon points="${ex.toFixed(1)},${(ey - 5).toFixed(1)} ${(ex + 5).toFixed(1)},${ey.toFixed(1)} ${ex.toFixed(1)},${(ey + 5).toFixed(1)} ${(ex - 5).toFixed(1)},${ey.toFixed(1)}" fill="${color}" stroke="#fff" stroke-width="1" />`);
    const shortEnd = endMarker.winner === 0 ? "終局:先勝" : endMarker.winner === 1 ? "終局:後勝" : "終局";
    svg.insertAdjacentHTML("beforeend", `<text x="${Math.min(ex, W - 48).toFixed(1)}" y="10" fill="${color}" font-size="9.5" font-weight="bold">${shortEnd}</text>`);
  }
}

function renderBranches(state) {
  const bar = el("branchBar");
  const branches = state.branches || [];
  if (branches.length <= 1) {
    bar.classList.add("hidden");
    bar.innerHTML = "";
    return;
  }
  bar.classList.remove("hidden");
  bar.innerHTML = "";
  for (const b of branches) {
    const chip = document.createElement("button");
    chip.className = `branch-chip ${b.active ? "active" : ""}`;
    chip.textContent = `${b.label} (${b.total_steps})`;
    chip.disabled = !state.can_jump || b.active;
    chip.addEventListener("click", () => switchBranch(b.branch_id));
    bar.appendChild(chip);
  }
}

function renderHistory(state) {
  renderBranches(state);
  const list = el("historyList");
  el("historyCount").textContent = `${state.step_count}/${state.branch_total_steps ?? state.total_history}`;
  list.innerHTML = "";

  const canJump = !!state.can_jump;
  const initEvalStr =
    state.initial_win_prob_p0 !== null && state.initial_win_prob_p0 !== undefined
      ? `${(state.initial_win_prob_p0 * 100).toFixed(0)}%`
      : "-";
  const startRow = document.createElement("div");
  startRow.className = `hist-row ${state.step_count === 0 ? "current" : ""}`;
  startRow.innerHTML = `<span class="hist-step">#0</span><span class="hist-seat">-</span><span class="hist-label">開始局面</span><span class="hist-eval">${initEvalStr}</span>`;
  if (canJump) {
    startRow.addEventListener("click", () => jumpToStep(0));
  } else {
    startRow.style.cursor = "default";
    startRow.title = "巻き戻すには上部の「検討へ切替」または終局後にクリックしてください";
  }
  list.appendChild(startRow);

  for (const h of state.history) {
    const row = document.createElement("div");
    const isCur = h.step_index + 1 === state.step_count;
    row.className = `hist-row ${isCur ? "current" : ""}`;
    const targetEval = h.post_win_prob_p0;
    const evalStr = targetEval !== null && targetEval !== undefined ? `${(targetEval * 100).toFixed(0)}%` : "-";
    const star = state.show_hint && h.is_ai_top ? "★" : "";
    row.innerHTML = `
      <span class="hist-step">#${h.step_index + 1}</span>
      <span class="hist-seat p${h.to_play}">${h.to_play === 0 ? "先" : "後"}</span>
      <span class="hist-label" title="${escapeHtml(h.label)}">${star}${escapeHtml(h.label)}</span>
      <span class="hist-eval">${evalStr}</span>
    `;
    if (canJump) {
      row.addEventListener("click", () => jumpToStep(h.step_index + 1));
    } else {
      row.style.cursor = "default";
      row.title = "巻き戻すには上部の「検討へ切替」または終局後にクリックしてください";
    }
    list.appendChild(row);
    const evs = (h.events || []).filter((e) => !(e.kind === "draw" && e.seat === state.viewer && state.mode !== "spectate"));
    if (evs.length) {
      const box = document.createElement("div");
      box.className = "hist-events";
      for (const e of evs) {
        const line = document.createElement("div");
        line.className = `hist-ev p${e.seat} ${e.important ? "important" : ""}`;
        line.textContent = `↳ ${e.text}${e.source ? `（${e.source}）` : ""}`;
        line.title = line.textContent;
        if (e.cards) {
          line.classList.add("clickable");
          line.title = "クリックでカード一覧";
          line.addEventListener("click", (ev) => { ev.stopPropagation(); openRevealedCards(e); });
        }
        box.appendChild(line);
      }
      list.appendChild(box);
    }
  }
  // 2026-12-03 review fix: the rest of the recorded line after a rewind (dimmed, click = jump there)
  for (const h of state.future_history || []) {
    const row = document.createElement("div");
    row.className = "hist-row future";
    const ev = h.post_win_prob_p0;
    row.innerHTML = `
      <span class="hist-step">#${h.step_index + 1}</span>
      <span class="hist-seat p${h.to_play}">${h.to_play === 0 ? "先" : "後"}</span>
      <span class="hist-label" title="${escapeHtml(h.label)}">${escapeHtml(h.label)}</span>
      <span class="hist-eval">${ev !== null && ev !== undefined ? `${(ev * 100).toFixed(0)}%` : "-"}</span>`;
    row.title = "この先の記録（クリックでこの局面へ）";
    if (canJump) row.addEventListener("click", () => jumpToStep(h.step_index + 1));
    list.appendChild(row);
    const fevs = (h.events || []).filter((e) => !(e.kind === "draw" && e.seat === state.viewer && state.mode !== "spectate"));
    if (fevs.length) {
      const box = document.createElement("div");
      box.className = "hist-events future";
      for (const e of fevs) {
        const line = document.createElement("div");
        line.className = `hist-ev p${e.seat}`;
        line.textContent = `↳ ${e.text}${e.source ? `（${e.source}）` : ""}`;
        line.title = line.textContent;
        box.appendChild(line);
      }
      list.appendChild(box);
    }
  }
  const cur = list.querySelector(".hist-row.current");
  if (cur && (state.future_history || []).length) {
    list.scrollTop += cur.getBoundingClientRect().top - list.getBoundingClientRect().top - list.clientHeight / 2;
  } else {
    list.scrollTop = list.scrollHeight;
  }
}

function render(state) {
  currentState = state;
  if (typeof syncFloatInspector === "function") syncFloatInspector(false); // the hovered card may be gone now
  if (state.session_id !== lastSessionId) {
    if (lastSessionId && !expectSessionChange) {
      showNotice("別のタブ（またはウィンドウ）で新しい対局が始まったため、その対局を表示しています。アリーナの対局は全タブで1つです。");
    }
    expectSessionChange = false;
    lastSessionId = state.session_id;
    showInspector(null);
    el("graphHoverInfo").textContent = "-";
  }
  closePopover();
  const showHint = !!state.show_hint;
  const bottomSeat = state.viewer;
  const topSeat = 1 - bottomSeat;
  const pBottom = state.players[String(bottomSeat)];
  const pTop = state.players[String(topSeat)];
  const actions = state.actions || [];

  const modeBadge = el("modeBadge");
  modeBadge.textContent = `${MODE_LABELS[state.mode] || state.mode}${state.disclosed_review && state.mode === "review" ? "(公開)" : ""}`;
  modeBadge.className = `mode-pill mode-${state.mode}`;

  el("seedBadge").textContent = state.seed !== null && state.seed !== undefined ? `Seed: ${state.seed}` : "Seed: 非公開";
  const customNoDraw = !!state.custom_hands && state.fixture_draw_count === 0;
  el("seedBadge").classList.toggle("no-draw", customNoDraw);
  if (state.custom_hands) el("seedBadge").textContent = customNoDraw ? "初手指定・ドローなし" : "初手指定";
  el("seedBadge").title = state.custom_hands
    ? (customNoDraw
      ? `初手を指定した対局です。ドローフェイズの通常ドローはありません（Seed: ${state.seed ?? "非公開"}）`
      : `初手を指定した対局です（通常ドローあり・Seed: ${state.seed ?? "非公開"}）`)
    : "";

  if (state.status === "error" && state.error_message) {
    showError(state.error_message);
  }

  setStatusText(
    state.done
      ? state.end_info?.label || "終局"
      : `Turn ${state.turn_count} / ${state.phase_name} / ${state.to_play === 0 ? "先攻" : "後攻"}(${
          state.to_play_ctrl === "human" ? "人間" : "AI"
        })の操作`
  );

  const banner = el("winnerBanner");
  if (state.done && state.end_info) {
    banner.innerHTML = `<span>${escapeHtml(state.end_info.label)}</span>`;
    if (lastGameCfg || state.mode === "match" || state.mode === "practice" || state.mode === "spectate") {
      const rb = document.createElement("button");
      rb.type = "button";
      rb.className = "btn rematch-btn";
      rb.textContent = "同じ設定で再戦";
      rb.title = "デッキ・AI・先攻後攻を同じにして新しい対局を始めます（シードは新しく）";
      rb.addEventListener("click", doRematch);
      banner.appendChild(rb);
      const sb = document.createElement("button");
      sb.type = "button";
      sb.className = "btn rematch-btn";
      sb.textContent = "先後入替で再戦";
      sb.title = "デッキ・AI・操作者を先攻と後攻で入れ替えて新しい対局を始めます";
      sb.addEventListener("click", doRematchSwapped);
      banner.appendChild(sb);
    }
    banner.classList.remove("hidden");
  } else {
    banner.classList.add("hidden");
  }
  const canSurrender = !state.done && (state.mode === "match" || state.mode === "practice")
    && Object.values(state.players).filter((p) => p.ctrl === "human").length === 1;
  el("btnSurrender").classList.toggle("hidden", !canSurrender);
  el("btnSurrender").disabled = busy;
  const playMode = !state.done && (state.mode === "match" || state.mode === "practice");
  el("btnAiPause").classList.toggle("hidden", !playMode);
  if (state.session_id !== lastPauseSession) { lastPauseSession = state.session_id; if (aiPaused) setAiPaused(false); }
  if (aiPaused && playMode && state.to_play_ctrl === "ai") setStatusText("相手AI一時停止中（「▶ 相手AI再開」で続きます）");

  // Topbar controls state
  el("chkShowHint").checked = showHint;
  el("chkShowHint").disabled = !state.can_toggle_hint || busy;
  el("hintToggleWrap").classList.toggle("disabled", !state.can_toggle_hint);

  el("chkRevealOpp").checked = !!state.reveal_opponent;
  el("chkRevealOpp").disabled = !state.can_toggle_reveal || state.mode === "spectate" || busy;
  el("revealToggleWrap").classList.toggle("disabled", !state.can_toggle_reveal || state.mode === "spectate");

  const showEnterReview = !state.done && (state.mode === "match" || state.mode === "practice");
  el("btnEnterReview").classList.toggle("hidden", !showEnterReview);
  el("btnEnterReview").disabled = busy;

  const practiceUndo = state.mode === "practice" && !state.done;
  const hasOwnDecision = (state.history || []).some((h) => h.to_play === state.viewer);
  el("btnUndo").textContent = practiceUndo ? "◀ 一手戻す" : "◀ 1判断戻る";
  el("btnUndo").title = practiceUndo
    ? "自分の直前の判断の前に戻る（クリックミス用・練習モードのみ。学習用の記録はそのまま有効）"
    : "1判断前の盤面へ戻る（検討/終局後）";
  el("btnUndo").disabled = busy || state.step_count === 0 || (practiceUndo ? !hasOwnDecision : !state.can_jump);
  if (state.session_id !== lockSessionId) {
    lockSessionId = state.session_id;
    const totalSteps = state.branch_total_steps ?? state.total_history ?? 0;
    // New review game (no recorded steps yet) starts unlocked; imported replays and switched reviews stay locked.
    reviewOpsEnabled = state.mode === "review" && totalSteps === 0;
    stopReplay();
  }
  const isReview = state.mode === "review";
  const locked = reviewLocked();
  el("reviewOpsWrap").classList.toggle("hidden", !isReview);
  el("chkReviewOps").checked = reviewOpsEnabled;
  el("chkReviewOps").disabled = busy;
  el("reviewOpsWrap").title = reviewOpsEnabled
    ? "操作できます（手を選ぶと分岐が作られます）。OFFで閲覧専用に戻ります"
    : "閲覧専用（操作ロック中）。ONにすると手を選んで分岐を作れます";
  const branchTotal = state.branch_total_steps ?? state.total_history ?? 0;
  el("btnNext").classList.toggle("hidden", !state.can_jump);
  el("btnNext").disabled = busy || !state.can_jump || state.step_count >= branchTotal;
  const canAiStepNow = !busy && !state.done && !locked && (state.to_play_ctrl === "ai" || state.can_ai_assist);
  el("btnAiStep").disabled = !canAiStepNow;
  if (locked) {
    el("btnAutoPlay").textContent = replayPlay ? "⏸ 停止" : "▶ 再生";
    el("btnAutoPlay").title = "記録された手順を1判断ずつ再生（操作ロック中）";
    el("btnAutoPlay").disabled = !replayPlay && (busy || state.step_count >= branchTotal);
  } else {
    if (!autoPlay) el("btnAutoPlay").textContent = "▶ AI自動進行";
    el("btnAutoPlay").title = "AIの手番を自動進行（観戦時は連続再生）";
    el("btnAutoPlay").disabled = busy || state.done;
  }
  el("btnAutoPlay").classList.toggle("hidden", !locked && (state.mode === "match" || state.mode === "practice"));
  el("btnExport").disabled = busy || !state.can_export;
  el("btnExport").title = state.can_export
    ? "現在のリプレイをJSON形式で保存"
    : "対戦・練習中は終局または検討切替後に保存できます";

  if (skipChainUntilTurn && (skipChainUntilTurn.sessionId !== state.session_id || skipChainUntilTurn.turnCount !== state.turn_count)) {
    skipChainUntilTurn = null;
  }
  updateChainToggleUI();

  if (typeof mdComputeTargetMarks === "function") mdComputeTargetMarks(state);
  const cardsBefore = moveAnim.capture();
  renderDuelBoard(state);
  for (const id of ["topHand", "bottomHand"]) el(id).style.setProperty("--n", String(Math.max(2, el(id).childElementCount)));
  renderArenaSideZones(state);
  renderSelfExtra(state);
  moveAnim.play(cardsBefore, state);
  renderEventBar(state);
  if (typeof renderEffectLog === "function") renderEffectLog(state);

  // Chain info is shown on board badges (CL1) and the inline confirmation bar to avoid 4x duplication.
  const chainBox = el("chainBox");
  if (chainBox) chainBox.classList.add("hidden");

  el("promptTitle").textContent = state.done ? "対局終了" : state.message_title;
  el("actionCount").textContent = actions.length;
  const actList = el("actionList");
  actList.innerHTML = "";
  const actEnabled = canHumanOrReviewAct();
  if (actions.length === 0 && !state.done) {
    const waitMsg =
      state.mode === "match" || state.mode === "practice"
        ? "相手AIが処理中です（効果発動や召喚は盤面上部に表示されます）..."
        : "相手AIの手番です（「AI 1判断」または「▶ AI自動進行」で進めてください）。";
    actList.innerHTML = `<div style="color:var(--muted);padding:8px;font-size:12px;">${waitMsg}</div>`;
  } else {
    if (state.message === "select_chain" && !chainPromptOff && actEnabled) {
      const quickOff = document.createElement("button");
      quickOff.type = "button";
      quickOff.className = "action-btn cancel-kind";
      quickOff.style.cssText = "border-color:#64748b;background:rgba(51,65,85,0.45);font-size:11px;";
      quickOff.innerHTML = `<span>🔕 チェーンが無い時の確認をOFFにする（チェーン中は確認します）</span>`;
      quickOff.addEventListener("click", () => {
        chainPromptOff = true;
        try {
          localStorage.setItem("ygo_arena_chain_off", "1");
        } catch {}
        updateChainToggleUI();
        const cancelAct = getSkippableChainCancelAction(currentState);
        if (cancelAct) doStep(cancelAct.index, true);
      });
      actList.appendChild(quickOff);
    }
    // phase moves first, highlighted (they used to be at the end, styled like 'cancel')
    const orderedActs = [...actions.filter((a) => a.kind === "phase"), ...actions.filter((a) => a.kind !== "phase")];
    for (const a of orderedActs) {
      const isEndPhase = a.kind === "phase" && a.phase === "End";
      const armed = isEndPhase && typeof mdIsEndArmed === "function" && mdIsEndArmed();
      const btn = document.createElement("button");
      btn.className = "action-btn" + (a.kind === "phase" ? " phase-kind" : "") + (isEndPhase ? " end-kind" : "") + (armed ? " armed" : "");
      if (showHint && a.is_ai_top) btn.classList.add("ai-top");
      if (a.kind === "cancel") btn.classList.add("cancel-kind");
      btn.disabled = !actEnabled;
      const probHtml =
        showHint && a.prob !== null && a.prob !== undefined
          ? `<span class="action-prob">${(a.prob * 100).toFixed(1)}%</span>`
          : "";
      const btnLabel = armed ? "もう一度押すとターンエンド" : a.label;
      btn.innerHTML = `<span>${escapeHtml(btnLabel)}</span>${probHtml}`;
      btn.addEventListener("click", () => {
        if (isEndPhase && typeof mdClickEndPhase === "function") {
          mdClickEndPhase(a.index, state);
          return;
        }
        doStep(a.index);
      });
      actList.appendChild(btn);
    }
  }

  if (typeof renderPhaseBar === "function") renderPhaseBar(state, actEnabled);
  if (typeof renderPhaseBanner === "function") renderPhaseBanner(state);
  if (typeof renderChainBar === "function") renderChainBar(state, actEnabled, showHint);
  if (typeof renderMdPrompt === "function") renderMdPrompt(state, actEnabled, showHint);

  renderEvalPanel(state);
  renderEvalGraph(state);
  renderHistory(state);
}

function getAiDelayMs(state) {
  const hist = state.history || [];
  const lastH = hist.length ? hist[hist.length - 1] : null;
  const hasChain = state.chain && state.chain.length > 0;
  const isVisibleReveal =
    lastH &&
    !lastH.secret_masked &&
    ["Activate", "Summon", "SpSummon", "FlipSummon", "Attack", "DirectAttack"].includes(lastH.act);
  const oppMoved = lastH && (lastH.events || []).some((e) => e.important && isOpponentEvent(e, state));
  const mult = AI_SPEED_MULT[aiSpeed] ?? 1;
  // review 4: an ATK/DEF change is shown for ~2.6 s; the next AI move redraws the board and cut it off after 0.2 s
  if (typeof arenaStatChanged !== "undefined" && arenaStatChanged) return Math.round(1800 * mult);
  if (hasChain || isVisibleReveal || oppMoved) return Math.round(950 * mult);
  if (lastH && (lastH.act === "None" || lastH.act === "Cancel")) return Math.round(280 * mult);
  return Math.round(180 * mult);
}

// AI speed (review 2026-12-03: 「ゆっくり確認したい／サクサク進めたい」), remembered in this browser
const AI_SPEED_MULT = { slow: 2.6, normal: 1, fast: 0.3 };
let aiSpeed = "normal";
try { aiSpeed = localStorage.getItem("arenaAiSpeed") || "normal"; } catch {}

function maybeScheduleFollowup(state) {
  clearAllAiTimers();
  if (!state || state.done || busy) return;

  const cancelAct = getSkippableChainCancelAction(state);
  if (cancelAct) {
    practiceAiTimer = setTimeout(() => {
      if (currentState && !currentState.done && !busy) {
        const cAct = getSkippableChainCancelAction(currentState);
        if (cAct) doStep(cAct.index, true);
      }
    }, 20);
    return;
  }

  const isPlayMode = state.mode === "match" || state.mode === "practice";
  if (isPlayMode && state.to_play_ctrl === "ai" && aiPaused) return; // 一時停止中
  if (isPlayMode && state.to_play_ctrl === "ai") {
    const delay = getAiDelayMs(state);
    practiceAiTimer = setTimeout(() => {
      if (currentState && !currentState.done && !busy && currentState.to_play_ctrl === "ai") {
        doAiStep();
      }
    }, delay);
    return;
  }

  if (autoPlay && (state.to_play_ctrl === "ai" || state.mode === "spectate")) {
    const delay = getAiDelayMs(state);
    autoTimer = setTimeout(() => {
      if (autoPlay && currentState && !currentState.done && !busy && (currentState.to_play_ctrl === "ai" || currentState.mode === "spectate")) {
        doAiStep();
      }
    }, delay);
  }
}

async function doStep(actionIndex, autoPass = false) {
  if (busy || !currentState) return;
  if (reviewLocked()) return; // review lock: no moves / branches
  if (typeof mdNoteStep === "function") mdNoteStep(actionIndex);
  clearAllAiTimers();
  busy = true;
  setStatusText("処理中...");
  try {
    const state = await api("/api/step", "POST", {
      action_index: actionIndex,
      auto_advance_ai: false,
      auto_pass: !!autoPass,
      state_version: currentState.state_version,
    });
    currentState = state;
  } catch (e) {
    showError(e.message);
  } finally {
    busy = false;
    if (currentState) {
      render(currentState);
      maybeScheduleFollowup(currentState);
    }
  }
}

async function doAiStep() {
  if (busy || !currentState || currentState.done) return;
  if (reviewLocked()) return; // review lock: the AI does not add moves either
  clearAllAiTimers();
  busy = true;
  setStatusText("AI判断中...");
  try {
    const state = await api("/api/ai_step", "POST", { state_version: currentState.state_version });
    currentState = state;
    if (state.done) stopAutoPlay();
  } catch (e) {
    stopAutoPlay();
    showError(e.message);
  } finally {
    busy = false;
    if (currentState) {
      render(currentState);
      maybeScheduleFollowup(currentState);
    }
  }
}

function scheduleAutoStep() {
  if (currentState) maybeScheduleFollowup(currentState);
}

function startAutoPlay() {
  autoPlay = true;
  el("btnAutoPlay").classList.add("active");
  el("btnAutoPlay").textContent = "⏸ AI停止";
  if (currentState && !currentState.done && (currentState.to_play_ctrl === "ai" || currentState.mode === "spectate")) {
    doAiStep();
  }
}

function stopAutoPlay() {
  autoPlay = false;
  clearAllAiTimers();
  el("btnAutoPlay").classList.remove("active");
  el("btnAutoPlay").textContent = "▶ AI自動進行";
}

async function jumpToStep(stepIdx, fromReplay = false) {
  if (busy || !currentState) return;
  if (!fromReplay) stopReplay();
  stopAutoPlay();
  busy = true;
  setStatusText("局面復元中...");
  try {
    const state = await api("/api/jump", "POST", {
      step_index: stepIdx,
      state_version: currentState.state_version,
    });
    currentState = state;
  } catch (e) {
    showError(e.message);
  } finally {
    busy = false;
    if (currentState) render(currentState);
  }
}

async function switchBranch(branchId) {
  if (busy || !currentState) return;
  stopReplay();
  stopAutoPlay();
  busy = true;
  setStatusText("枝を切り替え中...");
  try {
    const state = await api("/api/switch_branch", "POST", {
      branch_id: branchId,
      state_version: currentState.state_version,
    });
    currentState = state;
  } catch (e) {
    showError(e.message);
  } finally {
    busy = false;
    if (currentState) render(currentState);
  }
}

function populateDeckSelect(deckSelect, modelSelect, noteEl, defaultDeckId) {
  deckSelect.innerHTML = "";
  for (const d of catalog) {
    const opt = document.createElement("option");
    opt.value = d.id;
    opt.textContent = d.name + (d.available ? "" : " [利用不可]");
    opt.disabled = !d.available;
    if (d.id === defaultDeckId) opt.selected = true;
    deckSelect.appendChild(opt);
  }
  const syncModels = (keepId = null) => {
    const d = catalog.find((x) => x.id === deckSelect.value) || catalog[0];
    // 2026-12-03 (review: モデル選択肢が多くて迷う): normally only the deck's current model(s) — the first one (the
    // arena default) and those labelled 「採用」; 旧採用 / 研究候補 etc. only with 「旧モデルも表示」 (or when that model
    // is the one in use, e.g. a rematch of an older game).
    const showOld = !!(el("ngShowOldModels") && el("ngShowOldModels").checked);
    const keep = typeof keepId === "string" ? keepId : modelSelect.value;
    modelSelect.innerHTML = "";
    for (const m of d.models) {
      const current = m === d.models[0] || String(m.label || "").startsWith("採用");
      if (!showOld && !current && m.id !== keep) continue;
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.label + (m.available ? "" : " [ファイル不足]");
      opt.disabled = !m.available;
      modelSelect.appendChild(opt);
    }
    const updateNote = () => {
      const m = d.models.find((x) => x.id === modelSelect.value) || d.models[0];
      noteEl.textContent = m ? m.benchmark_note || "" : "";
    };
    if (keep && [...modelSelect.options].some((o) => o.value === keep && !o.disabled) && d.models.some((m) => m.id === keep)) modelSelect.value = keep;
    modelSelect.onchange = updateNote;
    updateNote();
  };
  deckSelect.onchange = () => syncModels("");
  deckSelect.resyncModels = (k) => syncModels(k ?? modelSelect.value);
  syncModels("");
}

function syncNewGameModalRules() {
  const mode = el("ngMode").value;
  const c0 = el("ngCtrl0");
  const c1 = el("ngCtrl1");
  const seedInput = el("ngSeed");

  if (mode === "spectate") {
    c0.value = "ai";
    c1.value = "ai";
    c0.disabled = true;
    c1.disabled = true;
    seedInput.disabled = false;
    seedInput.placeholder = "空欄でランダム";
  } else {
    c0.disabled = false;
    c1.disabled = false;
    if (c0.value === "human" && c1.value === "human") {
      c1.value = "ai";
    }
    if (mode === "match" || mode === "practice") {
      if (c0.value === "ai" && c1.value === "ai") {
        c0.value = "human";
      }
      seedInput.value = "";
      seedInput.disabled = true;
      seedInput.placeholder = "対戦・練習はサーバー自動生成";
    } else {
      seedInput.disabled = false;
      seedInput.placeholder = "空欄でランダム";
    }
  }
}

async function init() {
  const host = el("arenaBoardHost");
  mountDuelBoard(host);
  mountArenaExtras(host);
  updateChainToggleUI();
  document.addEventListener("click", closePopover);

  el("btnChainToggle").addEventListener("click", () => {
    if (isTurnSkipActive()) {
      skipChainUntilTurn = null;
      updateChainToggleUI();
      return;
    }
    chainPromptOff = !chainPromptOff;
    try {
      localStorage.setItem("ygo_arena_chain_off", chainPromptOff ? "1" : "0");
    } catch {}
    updateChainToggleUI();
    if (chainPromptOff && currentState) {
      const cancelAct = getSkippableChainCancelAction(currentState);
      if (cancelAct) doStep(cancelAct.index, true);
    }
  });

  el("chkShowHint").addEventListener("change", async (e) => {
    if (!currentState) return;
    try {
      const state = await api("/api/set_hint", "POST", {
        show_hint: e.target.checked,
        state_version: currentState.state_version,
      });
      render(state);
    } catch (err) {
      showError(err.message);
      render(currentState);
    }
  });

  el("chkRevealOpp").addEventListener("change", async (e) => {
    if (!currentState) return;
    try {
      const state = await api("/api/toggle_reveal", "POST", {
        reveal: e.target.checked,
        state_version: currentState.state_version,
      });
      render(state);
    } catch (err) {
      showError(err.message);
      render(currentState);
    }
  });

  el("btnEnterReview").addEventListener("click", async () => {
    if (!currentState || busy) return;
    if (!confirm("検討モードへ切り替えますか？\n（相手手札の公開・巻き戻し・リプレイ保存が可能になりますが、元の非公開対戦には戻せません）")) {
      return;
    }
    stopAutoPlay();
    busy = true;
    try {
      const state = await api("/api/enter_review", "POST", { state_version: currentState.state_version });
      render(state);
    } catch (err) {
      showError(err.message);
    } finally {
      busy = false;
      if (currentState) render(currentState);
    }
  });

  el("btnAiStep").addEventListener("click", doAiStep);
  el("btnUndo").addEventListener("click", async () => {
    if (!currentState || busy || currentState.step_count === 0) return;
    if (currentState.mode === "practice" && !currentState.done) {
      stopAutoPlay();
      busy = true;
      setStatusText("一手戻しています...");
      try {
        currentState = await api("/api/undo_own", "POST", { state_version: currentState.state_version });
        noAutoPassVersion = currentState.state_version;
      } catch (err) {
        showError(err.message);
      } finally {
        busy = false;
        if (currentState) {
          render(currentState);
          maybeScheduleFollowup(currentState); // review fix: an error used to leave the opponent AI stopped
        }
      }
      return;
    }
    if (currentState.step_count > 0) {
      jumpToStep(currentState.step_count - 1);
    }
  });
  el("btnAutoPlay").addEventListener("click", () => {
    if (reviewLocked()) {
      if (replayPlay) stopReplay();
      else {
        replayPlay = true;
        stepReplay();
      }
      if (currentState) render(currentState);
      return;
    }
    if (autoPlay) stopAutoPlay();
    else startAutoPlay();
  });
  el("btnNext").addEventListener("click", () => {
    if (!currentState || busy) return;
    const total = currentState.branch_total_steps ?? currentState.total_history ?? 0;
    if (currentState.step_count < total) jumpToStep(currentState.step_count + 1);
  });
  el("chkReviewOps").addEventListener("change", (e) => {
    reviewOpsEnabled = !!e.target.checked;
    stopReplay();
    stopAutoPlay();
    if (currentState) {
      render(currentState);
      if (!reviewOpsEnabled) clearAllAiTimers();
      else maybeScheduleFollowup(currentState);
    }
  });

  el("btnExport").addEventListener("click", async () => {
    try {
      const data = await api("/api/export");
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `ygo-replay-${data.seed}-${data.deck0}-vs-${data.deck1}.json`;
      a.click();
    } catch (err) {
      showError(err.message);
    }
  });

  el("fileImport").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    stopReplay();
    stopAutoPlay();
    busy = true;
    setStatusText("リプレイ検証・読込中...");
    try {
      const text = await file.text();
      expectSessionChange = true;
      const state = await api("/api/import", "POST", JSON.parse(text));
      lastGameCfg = null; // the imported game's settings are used from now on
      lockSessionId = state.session_id;
      reviewOpsEnabled = false; // imported replays always start locked (read-only)
      currentState = state;
    } catch (err) {
      showError(err.message);
    } finally {
      busy = false;
      e.target.value = "";
      if (currentState) render(currentState);
    }
  });

  // 2026-12-02 layer review: the action menu belongs to the list / board it was opened from, so it goes away when
  // the list closes or that area scrolls (it used to stay floating over the wrong card); Esc closes menu, then list.
  const closePile = () => {
    closePopover();
    el("pileModal").classList.add("hidden");
    const f = el("floatInspector");
    if (f) f.classList.add("hidden"); // review 3: it stayed behind after closing the list
  };
  el("pileModalClose").addEventListener("click", closePile);
  el("pileModalCloseBg").addEventListener("click", closePile);
  el("pileModalGrid").addEventListener("scroll", closePopover, { passive: true });
  el("arenaBoardHost").addEventListener("scroll", closePopover, { passive: true });
  window.addEventListener("resize", closePopover);
  window.addEventListener("scroll", closePopover, { passive: true }); // narrow layout: the page itself scrolls
  // Keys (review 2026-12-03): Esc closes the top-most thing only (menu → list → 新規対局; カード検索 closes itself),
  // ← / → one decision back / forward (review, after the end), Space ▶ 再生 / 停止 (review lock), Enter = 決定.
  document.addEventListener("keydown", (ev) => {
    const typing = ev.target && (ev.target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(ev.target.tagName));
    const csOpen = !!document.querySelector(".cs-modal:not(.hidden)");
    if (ev.key === "Escape") {
      if (csOpen) return; // card_search.js closes it
      const fi = el("floatInspector");
      if (fi && !fi.classList.contains("hidden")) { fi.classList.add("hidden"); return; }
      if (!el("cardPopover").classList.contains("hidden")) closePopover();
      else if (!el("pileModal").classList.contains("hidden")) closePile();
      else if (!el("newGameModal").classList.contains("hidden")) el("newGameModal").classList.add("hidden");
      else if (typeof clearChainSelection === "function" && typeof chainSelected !== "undefined" && chainSelected) clearChainSelection();
      return;
    }
    if (typing || csOpen || ev.ctrlKey || ev.metaKey || ev.altKey) return;
    if (!el("newGameModal").classList.contains("hidden") || !el("pileModal").classList.contains("hidden")) return;
    if (!currentState || busy) return;
    if ((ev.key === "ArrowLeft" || ev.key === "ArrowRight") && currentState.can_jump) {
      const total = currentState.branch_total_steps ?? currentState.total_history ?? 0;
      const to = currentState.step_count + (ev.key === "ArrowRight" ? 1 : -1);
      if (to >= 0 && to <= total) { ev.preventDefault(); jumpToStep(to); }
    } else if (ev.key === " " && reviewLocked()) {
      ev.preventDefault();
      el("btnAutoPlay").click();
    } else if (ev.key === "Enter") {
      const chainGo = document.querySelector("#arenaChainBar.active .chain-bar-go");
      if (chainGo) { ev.preventDefault(); chainGo.click(); return; }
      const ok = document.querySelector("#mdPrompt:not(.hidden) .md-btn.md-ok:not(:disabled)");
      if (ok) { ev.preventDefault(); ok.click(); }
    } else if (ev.key === "n" || ev.key === "N") {
      const chainNo = document.querySelector("#arenaChainBar.active .chain-bar-no");
      if (chainNo) { ev.preventDefault(); chainNo.click(); }
    }
  }, true);

  const closeNg = () => el("newGameModal").classList.add("hidden");
  const speedSel = el("selAiSpeed");
  if (speedSel) {
    speedSel.value = aiSpeed;
    speedSel.addEventListener("change", () => {
      aiSpeed = speedSel.value;
      try { localStorage.setItem("arenaAiSpeed", aiSpeed); } catch {}
    });
  }
  if (el("btnDeckView")) el("btnDeckView").addEventListener("click", () => openDeckView());
  // Right panel (review: 5 sections stacked, the log / history got 2-3 lines): click a section title to fold it.
  // Folded sections are remembered in this browser.
  let folded = [];
  try { folded = JSON.parse(localStorage.getItem("arenaFolded") || "[]"); } catch {}
  for (const sec of document.querySelectorAll(".right-panel > section")) {
    const head = sec.querySelector(":scope > .panel-header");
    if (!head) continue;
    const key = sec.className.split(" ")[0];
    head.classList.add("foldable");
    head.title = "クリックで折りたたむ／開く";
    if (folded.includes(key)) sec.classList.add("folded");
    head.addEventListener("click", (ev) => {
      if (ev.target.closest("button, a, input, select")) return;
      sec.classList.toggle("folded");
      folded = [...document.querySelectorAll(".right-panel > section.folded")].map((x) => x.className.split(" ")[0]);
      try { localStorage.setItem("arenaFolded", JSON.stringify(folded)); } catch {}
    });
  }
  document.addEventListener("click", (ev) => { // close 「その他」 when clicking elsewhere / after choosing
    const m = el("moreMenu");
    if (m && m.open && (!m.contains(ev.target) || ev.target.closest(".more-menu-body button, .more-menu-body a"))) m.open = false;
  });
  el("fileImport").addEventListener("change", () => { const m = el("moreMenu"); if (m) m.open = false; });
  el("moreMenu").addEventListener("toggle", () => {
    const body = el("moreMenu").querySelector(".more-menu-body");
    body.style.left = ""; body.style.right = "";
    if (!el("moreMenu").open) return;
    const r = body.getBoundingClientRect();
    if (r.left < 8) { body.style.right = "auto"; body.style.left = "0"; }
  });
  el("btnNewGame").addEventListener("click", () => {
    prefillNewGame();
    syncNewGameModalRules();
    el("newGameModal").classList.remove("hidden");
  });
  el("btnDeckRecipe0").addEventListener("click", () => openDeckView(el("ngDeck0").value));
  el("btnDeckRecipe1").addEventListener("click", () => openDeckView(el("ngDeck1").value));
  el("btnSurrender").addEventListener("click", doSurrender);
  el("btnAiPause").addEventListener("click", () => setAiPaused(!aiPaused));
  el("btnSwapSeats").addEventListener("click", swapNewGameSeats);
  el("ngShowOldModels").addEventListener("change", () => {
    el("ngDeck0").resyncModels && el("ngDeck0").resyncModels();
    el("ngDeck1").resyncModels && el("ngDeck1").resyncModels();
  });
  el("newGameClose").addEventListener("click", closeNg);
  el("newGameCloseBg").addEventListener("click", closeNg);
  el("btnCancelNewGame").addEventListener("click", closeNg);

  el("ngMode").addEventListener("change", syncNewGameModalRules);
  el("ngCtrl0").addEventListener("change", () => {
    const mode = el("ngMode").value;
    if (mode !== "spectate" && el("ngCtrl0").value === "human") el("ngCtrl1").value = "ai";
    else if ((mode === "match" || mode === "practice") && el("ngCtrl0").value === "ai") el("ngCtrl1").value = "human";
    syncNewGameModalRules();
  });
  el("ngCtrl1").addEventListener("change", () => {
    const mode = el("ngMode").value;
    if (mode !== "spectate" && el("ngCtrl1").value === "human") el("ngCtrl0").value = "ai";
    else if ((mode === "match" || mode === "practice") && el("ngCtrl1").value === "ai") el("ngCtrl0").value = "human";
    syncNewGameModalRules();
  });

  el("newGameForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const cfg = {
      mode: el("ngMode").value,
      ctrl0: el("ngCtrl0").value,
      deck0: el("ngDeck0").value,
      model0_id: el("ngModel0").value,
      ctrl1: el("ngCtrl1").value,
      deck1: el("ngDeck1").value,
      model1_id: el("ngModel1").value,
      seed: el("ngSeed").disabled ? "" : el("ngSeed").value,
      use_position_adapter: el("ngPosAdapter").checked,
      ...openingHands.get(),
    };
    if (!confirmDiscardGame()) return;
    closeNg();
    await startNewGame(cfg);
  });

  openingHands.init();
  const catRes = await api("/api/catalog");
  catalog = catRes.decks;
  populateDeckSelect(el("ngDeck0"), el("ngModel0"), el("ngNote0"), "Artmage");
  populateDeckSelect(el("ngDeck1"), el("ngModel1"), el("ngNote1"), "BrandedDracotail");
  syncNewGameModalRules();

  const state = await api("/api/state");
  render(state);
  maybeScheduleFollowup(state);
}

init().catch((err) => {
  console.error(err);
  showError(`初期化失敗: ${err.message}`);
  setStatusText("初期化エラー");
});
