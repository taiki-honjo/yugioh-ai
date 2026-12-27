// Master Duel style prompts (user request 2026-11-19): card-image dialogs for searches / card choices, chain
// confirmation, yes/no, options and position, plus short action menus on cards. The side action list stays as is
// (same action indices; every button here only calls doStep(index)).

const MD_DIALOG_MESSAGES = new Set([
  "select_card", "select_tribute", "select_unselect_card", "select_sum",
  "select_effectyn", "select_yesno", "select_option", "select_position", "announce_card",
  // review 2: these were only in the left panel's list (nothing on screen with the left panel closed)
  "announce_attrib", "announce_race", "announce_number", "select_counter",
]);
const MD_ACT_SHORT = {
  Activate: "発動", Summon: "召喚", SpSummon: "特殊召喚", MSet: "セット", Set: "セット",
  Repo: "表示形式変更", Attack: "攻撃", Pendulum: "P召喚", DirectAttack: "直接攻撃", FlipSummon: "反転召喚",
};
let mdPromptMinimized = false;
let mdPromptKey = "";
let mdPendingIndex = null;

function mdShortLabel(a) {
  const base = MD_ACT_SHORT[a.act] || a.label;
  if (a.act === "Activate") {
    const eff = (a.effect_text || "").trim();
    return eff && eff !== a.card_name && eff !== "発動" ? `効果発動：${eff}` : "効果発動";
  }
  if (a.act === "MSet") return "裏側守備でセット";
  return base;
}

const mdCardInfoCache = new Map();
let mdCardInfoWanted = 0; // the card the pointer is on now (0 = none): a late answer for another card is dropped
async function mdShowCardInfo(code, force = false) {
  if (!code || typeof showInspector !== "function") return;
  mdCardInfoWanted = code;
  let info = mdCardInfoCache.get(code);
  if (!info) {
    try {
      const res = await fetch(`/api/card?code=${code}`);
      if (!res.ok) return;
      info = await res.json();
      mdCardInfoCache.set(code, info);
    } catch { return; }
  }
  if (!force && mdCardInfoWanted !== code) return; // hover moved on: drop the late answer (a tap always shows it)
  showInspector(info);
}

function mdCardFace(code, name, extraClass = "") {
  const face = document.createElement("div");
  face.className = `md-card ${extraClass}`;
  if (code) face.addEventListener("mouseenter", () => mdShowCardInfo(code));
  if (code) face.addEventListener("mouseleave", () => { mdCardInfoWanted = 0; if (typeof syncFloatInspector === "function") syncFloatInspector(false); });
  if (code) face.addEventListener("click", () => mdShowCardInfo(code, true)); // touch screens: tap shows the text
  if (code) {
    const img = document.createElement("img");
    img.src = `/card-images/${code}.jpg`;
    img.alt = name || "";
    img.draggable = false;
    img.addEventListener("error", () => { img.remove(); face.classList.add("no-image"); });
    face.appendChild(img);
  } else {
    face.classList.add("facedown");
  }
  const nm = document.createElement("div");
  nm.className = "md-card-name";
  nm.textContent = code ? (name || "") : "裏向きカード";
  face.appendChild(nm);
  return face;
}

function mdHintTag(a, showHint) {
  if (!showHint || a.prob === null || a.prob === undefined) return null;
  const t = document.createElement("div");
  t.className = "md-hint" + (a.is_ai_top ? " top" : "");
  t.textContent = `${a.is_ai_top ? "AI推奨 " : ""}${(a.prob * 100).toFixed(0)}%`;
  return t;
}

function mdWithPct(text, a, showHint) {
  if (!showHint || a.prob === null || a.prob === undefined) return text;
  return `${text}（${a.is_ai_top ? "AI推奨 " : ""}${(a.prob * 100).toFixed(0)}%）`;
}

function mdButton(text, cls, onClick) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = `md-btn ${cls || ""}`;
  b.textContent = text;
  b.addEventListener("click", onClick);
  return b;
}

function closeMdPrompt() {
  mdCardInfoWanted = 0;
  if (typeof syncFloatInspector === "function") syncFloatInspector(false);
  const host = document.getElementById("mdPrompt");
  if (host) host.classList.add("hidden");
  const tab = document.getElementById("mdPromptTab");
  if (tab) tab.classList.add("hidden");
}

function ensureMdHosts() {
  let host = document.getElementById("mdPrompt");
  if (!host) {
    host = document.createElement("div");
    host.id = "mdPrompt";
    host.className = "md-prompt hidden";
    document.body.appendChild(host);
    const tab = document.createElement("button");
    tab.id = "mdPromptTab";
    tab.type = "button";
    tab.className = "md-prompt-tab hidden";
    tab.textContent = "▲ 選択に戻る";
    tab.addEventListener("click", () => { mdPromptMinimized = false; if (currentState) renderMdPrompt(currentState, true, !!currentState.show_hint); });
    document.body.appendChild(tab);
  }
  return host;
}

// Card choices (search, targets, materials, costs): click = choose (highlight), 決定 / double click = confirm.
function mdRenderSelect(body, footer, actions, showHint) {
  const cards = actions.filter((a) => a.kind === "select" || a.kind === "card");
  const others = actions.filter((a) => !(a.kind === "select" || a.kind === "card"));
  const grid = document.createElement("div");
  grid.className = "md-card-grid";
  for (const a of cards) {
    const cell = document.createElement("div");
    cell.className = "md-choice" + (mdPendingIndex === a.index ? " picked" : "") + (showHint && a.is_ai_top ? " ai-top" : "");
    cell.appendChild(mdCardFace(a.code, a.card_name));
    if (a.zone_label) {
      const z = document.createElement("div");
      z.className = "md-zone";
      z.textContent = a.zone_label;
      cell.appendChild(z);
    }
    const h = mdHintTag(a, showHint);
    if (h) cell.appendChild(h);
    cell.dataset.index = String(a.index);
    cell.addEventListener("click", () => {
      mdPendingIndex = a.index;
      for (const c of grid.querySelectorAll(".md-choice.picked")) c.classList.remove("picked");
      cell.classList.add("picked");
      ok.disabled = false;
    });
    cell.addEventListener("dblclick", () => { mdPendingIndex = null; doStep(a.index); });
    grid.appendChild(cell);
  }
  body.appendChild(grid);
  // 2026-12-05 (user: 決定と選択終了をよく間違える): in a multi-card choice the engine takes one card per step, so
  // 「決定」 only ADDS the highlighted card and 「選択終了」 ends the choice. The two now read and look different
  // (「＋ このカードを追加」 blue = Enter / 「選択を終える（n枚で確定）」 green outline, apart), the cards chosen so
  // far are listed, and 選択終了 with a card still highlighted adds that card first (it used to drop it silently).
  const finishActs = others.filter((a) => a.finish);
  const multi = finishActs.length > 0;
  const got = Array.isArray(currentState && currentState.multi_select) ? currentState.multi_select[0] : null;
  if (multi) {
    const chosen = mdChosenSoFar(currentState, got);
    const line = document.createElement("div");
    line.className = "md-chosen-line";
    line.textContent = chosen.length ? `選択済み：${chosen.join("、")}` : "まだ1枚も選んでいません";
    body.appendChild(line);
  }
  const ok = mdButton(multi ? "＋ このカードを追加" : "決定", "primary md-ok", () => {
    if (mdPendingIndex === null) return;
    const idx = mdPendingIndex;
    mdPendingIndex = null;
    doStep(idx);
  });
  if (multi) ok.title = "光らせたカードを選択に加えます（選択はまだ終わりません）。Enterキーでも押せます";
  ok.disabled = mdPendingIndex === null || !cards.some((a) => a.index === mdPendingIndex);
  footer.appendChild(ok);
  for (const a of others) {
    let b;
    if (a.finish) {
      const sep = document.createElement("span");
      sep.className = "md-footer-sep";
      footer.appendChild(sep);
      b = mdButton("", "finish", () => {
        const pick = cards.some((c) => c.index === mdPendingIndex) ? mdPendingIndex : null;
        mdPendingIndex = null;
        if (pick === null) doStep(a.index);
        else mdAddThenFinish(pick);
      });
      const setLabel = () => {
        const picked = cards.some((c) => c.index === mdPendingIndex);
        const n = got === null ? null : got + (picked ? 1 : 0);
        b.textContent = (picked ? "このカードも入れて終える" : "選択を終える") + (n === null ? "" : `（${n}枚で確定）`);
        b.title = picked ? "光らせたカードを加えてから、選択を終えます" : "ここまでに選んだカードで確定します";
      };
      setLabel();
      grid.addEventListener("click", () => setLabel());
    } else {
      b = mdButton(a.label, "secondary", () => doStep(a.index));
    }
    const h = mdHintTag(a, showHint);
    if (h) b.title = (b.title ? b.title + "／" : "") + h.textContent;
    footer.appendChild(b);
  }
}

// The cards picked so far in the current multi-card choice: the last `got` human steps of the history.
function mdChosenSoFar(state, got) {
  if (!state || !got) return [];
  const hist = (state.history || []).filter((h) => h.ctrl === "human");
  return hist.slice(-got).map((h) => String(h.label || "").replace(/\s*\[[^\]]*\]\s*$/, ""));
}

// 選択終了 with a highlighted card: add it, then (if the same choice is still open) end the choice.
async function mdAddThenFinish(pickIdx) {
  const before = currentState;
  await doStep(pickIdx);
  const s = currentState;
  if (!s || s === before || s.done || !canHumanOrReviewAct()) return;
  if (s.message !== before.message || s.to_play !== before.to_play) return;
  const fin = (s.actions || []).find((x) => x.finish);
  if (fin) await doStep(fin.index);
}

// Chain confirmation: activatable cards as images, "チェーンしない" button.
function mdRenderChain(body, footer, actions, showHint) {
  const acts = actions.filter((a) => a.kind !== "cancel");
  const grid = document.createElement("div");
  grid.className = "md-card-grid";
  for (const a of acts) {
    const cell = document.createElement("div");
    cell.className = "md-choice" + (showHint && a.is_ai_top ? " ai-top" : "");
    cell.appendChild(mdCardFace(a.code, a.card_name));
    const z = document.createElement("div");
    z.className = "md-zone";
    z.textContent = [a.zone_label, a.effect_text && a.effect_text !== a.card_name ? a.effect_text : ""].filter(Boolean).join(" / ");
    cell.appendChild(z);
    const h = mdHintTag(a, showHint);
    if (h) cell.appendChild(h);
    cell.appendChild(mdButton("発動する", "primary small", () => doStep(a.index)));
    grid.appendChild(cell);
  }
  body.appendChild(grid);
  for (const a of actions.filter((x) => x.kind === "cancel")) footer.appendChild(mdButton("チェーンしない", "secondary", () => doStep(a.index)));
}

// Yes / no and "use the effect?" questions.
function mdRenderYesNo(body, footer, actions, showHint) {
  const yes = actions.filter((a) => a.kind !== "cancel");
  const no = actions.filter((a) => a.kind === "cancel");
  const card = yes.find((a) => a.code);
  if (card) {
    const row = document.createElement("div");
    row.className = "md-yesno-card";
    row.appendChild(mdCardFace(card.code, card.card_name));
    const txt = document.createElement("div");
    txt.className = "md-yesno-text";
    txt.textContent = card.effect_text && card.effect_text !== card.card_name ? card.effect_text : `${card.card_name}の効果を使用しますか？`;
    row.appendChild(txt);
    body.appendChild(row);
  }
  for (const a of yes) {
    const b = mdButton(mdWithPct(yes.length > 1 ? a.label : "はい", a, showHint), "primary", () => doStep(a.index));
    if (showHint && a.is_ai_top) b.classList.add("ai-top");
    footer.appendChild(b);
  }
  for (const a of no) {
    const b = mdButton(mdWithPct("いいえ", a, showHint), "secondary", () => doStep(a.index));
    if (showHint && a.is_ai_top) b.classList.add("ai-top");
    footer.appendChild(b);
  }
}

function mdRenderOption(body, footer, actions, showHint) {
  const list = document.createElement("div");
  list.className = "md-option-list";
  for (const a of actions) {
    const b = mdButton(mdWithPct(a.label, a, showHint), a.kind === "cancel" ? "secondary wide" : "primary wide", () => doStep(a.index));
    if (showHint && a.is_ai_top) b.classList.add("ai-top");
    list.appendChild(b);
  }
  body.appendChild(list);
}

function mdRenderPosition(body, footer, actions, showHint) {
  const grid = document.createElement("div");
  grid.className = "md-card-grid";
  for (const a of actions) {
    const cell = document.createElement("div");
    const defense = a.position === 4 || a.position === 8 || /守備/.test(a.label);
    const facedown = a.position === 8 || a.position === 2 || /裏側/.test(a.label);
    cell.className = "md-choice" + (showHint && a.is_ai_top ? " ai-top" : "");
    cell.appendChild(mdCardFace(facedown ? 0 : a.code, a.card_name, defense ? "defense" : ""));
    const z = document.createElement("div");
    z.className = "md-zone";
    z.textContent = a.label.replace(`${a.card_name}：`, "");
    cell.appendChild(z);
    const h = mdHintTag(a, showHint);
    if (h) cell.appendChild(h);
    cell.addEventListener("click", () => doStep(a.index));
    grid.appendChild(cell);
  }
  body.appendChild(grid);
}

// ---- right click / long press menu, drag and drop from hand to a zone (ideas from a manual duel simulator) ----
let mdDrag = null;          // {card, actions} while a hand card is dragged
let mdPendingDrop = null;   // {owner, zone, slot, acts, armed}: pick this zone automatically at the next own select_place
const MD_DROP_ACTS = { mzone: ["Summon", "SpSummon", "MSet"], szone: ["Activate", "Set"] };

function mdAttachCardGestures(tile, card, actions, showHint) {
  tile.addEventListener("click", () => { mdPendingDrop = null; });  // a normal click starts a new action: forget a cancelled drop
  if (!actions.length) return;
  if (typeof isBoardPickActive === "function" && isBoardPickActive()) return;
  const open = () => { if (canHumanOrReviewAct()) openCardPopover(tile, card, actions, showHint); };
  tile.addEventListener("contextmenu", (ev) => { ev.preventDefault(); ev.stopPropagation(); open(); });
  let timer = null;
  tile.addEventListener("touchstart", () => { timer = setTimeout(open, 450); }, { passive: true });
  for (const t of ["touchend", "touchmove", "touchcancel"]) tile.addEventListener(t, () => clearTimeout(timer), { passive: true });
  const droppable = actions.filter((a) => MD_DROP_ACTS.mzone.includes(a.act) || MD_DROP_ACTS.szone.includes(a.act));
  if (!droppable.length || !actions.some((a) => a.spec_coord && a.spec_coord.zone === "hand")) return;
  tile.draggable = true;
  tile.classList.add("md-draggable");
  tile.addEventListener("dragstart", (ev) => {
    if (!canHumanOrReviewAct()) { ev.preventDefault(); return; }
    mdDrag = { card, actions: droppable };
    ev.dataTransfer.effectAllowed = "move";
    try { ev.dataTransfer.setData("text/plain", card.name || "card"); } catch {}
    document.body.classList.add("md-dragging");
  });
  tile.addEventListener("dragend", () => { mdDrag = null; document.body.classList.remove("md-dragging"); });
}

function mdDropCandidates(zone) {
  if (!mdDrag || !MD_DROP_ACTS[zone]) return [];
  const st = ["spell", "trap"].includes(mdDrag.card && mdDrag.card.frame);
  // review fix: a hand trap monster dropped on the S/T zone matched "Activate" and was activated
  return mdDrag.actions.filter((a) => MD_DROP_ACTS[zone].includes(a.act) && (zone !== "szone" || st));
}

// review fix: a drop whose menu was cancelled stayed armed and later placed another card in that zone. The drop only
// counts if the very next action taken is one of the dropped card's candidates.
function mdNoteStep(actionIndex) {
  if (!mdPendingDrop) return;
  if (!mdPendingDrop.armed && mdPendingDrop.acts.includes(actionIndex)) mdPendingDrop.armed = true;
  else if (!mdPendingDrop.armed) mdPendingDrop = null;
}

function mdAttachZoneDrop(div, owner, zone, slot, showHint) {
  div.addEventListener("dragover", (ev) => {
    if (!currentState || owner !== currentState.to_play || !mdDropCandidates(zone).length) return;
    if (div.querySelector(".card-tile")) return; // occupied zone: not a drop target
    ev.preventDefault();
    div.classList.add("md-drop-target");
  });
  div.addEventListener("dragleave", () => div.classList.remove("md-drop-target"));
  div.addEventListener("drop", (ev) => {
    ev.preventDefault();
    div.classList.remove("md-drop-target");
    const cands = mdDropCandidates(zone);
    const card = mdDrag && mdDrag.card;
    mdDrag = null;
    document.body.classList.remove("md-dragging");
    if (!cands.length || !canHumanOrReviewAct() || div.querySelector(".card-tile")) return;
    mdPendingDrop = { owner, zone, slot, acts: cands.map((a) => a.index), armed: false };
    if (cands.length === 1) doStep(cands[0].index);
    else openCardPopover(div, card, cands, showHint);
  });
}

function mdApplyPendingDrop(state, actEnabled) {
  if (!mdPendingDrop || !actEnabled) return false;
  if (state.message === "select_idlecmd" || state.message === "select_battlecmd" || state.done) { mdPendingDrop = null; return false; }
  if (state.message !== "select_place") return false;
  if (!mdPendingDrop.armed) { mdPendingDrop = null; return false; }
  const d = mdPendingDrop;
  mdPendingDrop = null;
  const a = (state.actions || []).find((x) => x.board_coord && x.board_coord.owner === d.owner && x.board_coord.zone === d.zone && x.board_coord.slot === d.slot);
  if (!a) return false;
  setTimeout(() => doStep(a.index), 0);
  return true;
}

function renderMdPrompt(state, actEnabled, showHint) {
  if (mdApplyPendingDrop(state, actEnabled)) { closeMdPrompt(); return; }
  const host = ensureMdHosts();
  const tab = document.getElementById("mdPromptTab");
  const actions = state.actions || [];
  if (!actEnabled || state.done || !MD_DIALOG_MESSAGES.has(state.message) || actions.length === 0 || isBoardPickActive(state)) {
    closeMdPrompt();
    mdPendingIndex = null;
    return;
  }
  const key = `${state.session_id}:${state.state_version}`;
  if (key !== mdPromptKey) {
    mdPromptKey = key;
    mdPromptMinimized = false;
    if (!actions.some((a) => a.index === mdPendingIndex)) mdPendingIndex = null;
  }
  if (mdPromptMinimized) {
    host.classList.add("hidden");
    tab.classList.remove("hidden");
    return;
  }
  tab.classList.add("hidden");
  host.innerHTML = "";
  host.classList.remove("hidden");

  const head = document.createElement("div");
  head.className = "md-prompt-head";
  const title = document.createElement("div");
  title.className = "md-prompt-title";
  const timing = state.chain_timing || {};
  title.textContent = state.message === "select_chain"
    ? (timing.label ? (timing.phase_window ? "効果を発動しますか？" : `${timing.label}：発動しますか？`) : "チェーンしますか？")
    : (state.select_hint || state.message_title || "選択してください");
  if (state.select_hint_is_target) title.textContent = "🎯 " + title.textContent;
  if (Array.isArray(state.multi_select) && state.multi_select[2] > 1) {
    const [got, mn, mx] = state.multi_select;
    const need = mn === mx ? `${mn}枚` : `${mn}〜${mx}枚`;
    title.textContent += `（${need}選択・${got}枚選択済み）`;
  }
  title.insertAdjacentHTML("afterbegin", askedSeatChip(state));
  head.appendChild(title);
  host.appendChild(head);
  if (state.message === "select_chain" && timing.phase_window) {
    const tb = document.createElement("div");
    tb.className = "md-timing-banner";
    tb.textContent = `⏱ ${timing.label}`;
    host.appendChild(tb);
  }

  if (state.chain && state.chain.length > 0) {
    const ch = document.createElement("div");
    ch.className = "md-chain-strip";
    ch.innerHTML = "チェーン中: " + state.chain.map((c) => {
      const who = c.player === state.viewer ? "自分" : "相手";
      const tg = (c.targets || []).length ? ` <span class="md-chain-tgt">🎯${c.targets.map((t) => escapeHtml(mdTargetText(t))).join("、")}</span>` : "";
      return `<span class="md-chain-item">CL${c.link} ${who}「${escapeHtml(c.name)}」${tg}</span>`;
    }).join(" → ");
    if (state.select_hint_is_target) {
      const last = state.chain[state.chain.length - 1];
      const sub = document.createElement("div");
      sub.className = "md-target-sub";
      sub.textContent = `CL${last.link}「${last.name}」の効果の対象を選んでいます`;
      host.appendChild(sub);
    }
    host.appendChild(ch);
  }

  const body = document.createElement("div");
  body.className = "md-prompt-body";
  // 2026-12-05 (user: 盤面を見るは右上なのに選択に戻るは左下で使いにくい): 「盤面を見る」 now sits at the bottom-left of
  // the dialog, and 「▲ 選択に戻る」 appears in exactly that spot (CSS: same left / bottom), so the two toggle in place.
  const footRow = document.createElement("div");
  footRow.className = "md-prompt-footrow";
  const boardBtn = mdButton("盤面を見る ▼", "ghost md-board-btn", () => { mdPromptMinimized = true; renderMdPrompt(state, actEnabled, showHint); });
  boardBtn.title = "選択を一旦しまって盤面を見ます（同じ場所の「▲ 選択に戻る」で戻ります）";
  footRow.appendChild(boardBtn);
  const footer = document.createElement("div");
  footer.className = "md-prompt-footer";
  const m = state.message;
  if (m === "select_chain") mdRenderChain(body, footer, actions, showHint);
  else if (m === "select_effectyn" || m === "select_yesno") mdRenderYesNo(body, footer, actions, showHint);
  else if (m === "select_option" || m === "announce_attrib" || m === "announce_race" || m === "announce_number") mdRenderOption(body, footer, actions, showHint);
  else if (m === "select_position") mdRenderPosition(body, footer, actions, showHint);
  else mdRenderSelect(body, footer, actions, showHint);
  host.appendChild(body);
  footRow.appendChild(footer);
  const spacer = document.createElement("span");
  spacer.className = "md-footrow-spacer";
  footRow.appendChild(spacer);
  host.appendChild(footRow);
}

// ---------------------------------------------------------------- effect targets (user request 2026-11-19)
// The arena native reports, per chain link, the activating card's place and the cards it targeted. Shown as:
//   - board marks: 🎯CLn on targeted cards, CLn on the activating card (active chain; after the chain resolves, the last
//     chain's marks stay, faded, until the human's next decision);
//   - the chain strip and the MD dialog list each link's targets;
//   - 効果ログ (right panel): every activation of the game with its targets, so AI chains that resolve in one go stay readable.
let mdTargetMarks = new Map();

function mdCardKey(owner, location, sequence) { return `${owner}:${location}:${sequence}`; }

function mdLastHumanStep(state) {
  let last = -1;
  for (const h of state.history || []) if (h.ctrl === "human") last = Math.max(last, h.step_index);
  return last;
}

function mdTargetText(t) {
  return `${t.zone}「${t.name}」`;
}

function mdComputeTargetMarks(state) {
  mdTargetMarks = new Map();
  const add = (ref, kind, link, faded) => {
    if (!ref) return;
    const k = mdCardKey(ref.owner, ref.location, ref.sequence);
    const m = mdTargetMarks.get(k) || { target: [], source: [], faded: true, code: ref.code };
    m[kind].push(link);
    m.faded = m.faded && faded;
    mdTargetMarks.set(k, m);
  };
  const chain = state.chain || [];
  if (chain.length) {
    for (const c of chain) {
      add(c.source, "source", c.link, false);
      for (const t of c.targets || []) add(t, "target", c.link, false);
    }
    return;
  }
  // No active chain: the last chain (from 効果ログ) if it happened after the human's last decision.
  const log = state.chain_log || [];
  if (!log.length) return;
  let i = log.length - 1;
  while (i > 0 && log[i].link > 1) i--;
  const since = mdLastHumanStep(state);
  for (const e of log.slice(i)) {
    if (e.step_index <= since) continue;
    add(e.source, "source", e.link, true);
    for (const t of e.targets || []) add(t, "target", e.link, true);
  }
}

function mdDecorateTile(tile, card) {
  const m = mdTargetMarks.get(mdCardKey(card.controller, card.location, card.sequence));
  if (!m) return;
  if (m.code && card.code && m.code !== card.code) return; // the card that was there has moved
  if (m.target.length) {
    tile.classList.add("md-targeted");
    const b = document.createElement("div");
    b.className = "md-target-badge";
    b.textContent = "🎯" + m.target.map((n) => `CL${n}`).join(",");
    b.title = "効果の対象";
    tile.appendChild(b);
  }
  if (m.source.length) {
    tile.classList.add("md-chain-source");
    const b = document.createElement("div");
    b.className = "md-source-badge";
    b.textContent = m.source.map((n) => `CL${n}`).join(",");
    b.title = "発動中の効果";
    tile.appendChild(b);
  }
  if (m.faded) tile.classList.add("md-mark-faded");
}

function mdChainTargetsHtml(c) {
  if (!c.targets || !c.targets.length) return "";
  return `<div class="chain-link-tgt">🎯 対象: ${c.targets.map((t) => escapeHtml(mdTargetText(t))).join("、")}</div>`;
}

function renderEffectLog(state) {
  const box = document.getElementById("effectLogList");
  if (!box) return;
  const log = state.chain_log || [];
  const cnt = document.getElementById("effectLogCount");
  if (cnt) cnt.textContent = String(log.length);
  box.innerHTML = "";
  if (!log.length) {
    box.innerHTML = `<div class="effect-log-empty">まだ効果の発動はありません</div>`;
    return;
  }
  for (const e of log.slice(-40)) {
    const row = document.createElement("div");
    const self = e.player === state.viewer;
    row.className = `effect-log-row ${self ? "p-self" : "p-opp"}${e.link === 1 ? " chain-start" : ""}`;
    const tg = (e.targets || []).length
      ? `<div class="effect-log-tgt">🎯 ${e.targets.map((t) => escapeHtml(mdTargetText(t))).join("、")}</div>`
      : "";
    row.innerHTML = `
      <span class="effect-log-meta">T${e.turn} CL${e.link}</span>
      <img class="effect-log-thumb" src="/card-images/${e.code}.jpg" alt="" onerror="this.style.display='none'" />
      <div class="effect-log-body">
        <div class="effect-log-name">${self ? "自分" : "相手"}：${escapeHtml(e.name)}${e.effect_text ? ` <span class="effect-log-eff">${escapeHtml(e.effect_text)}</span>` : ""}</div>
        ${tg}
      </div>`;
    row.title = `判断 #${e.step_index} の直後`;
    box.appendChild(row);
  }
  box.scrollTop = box.scrollHeight;
}

// ---------------------------------------------------------------- phase bar (user request 2026-11-19)
// 「メインフェイズなどの終了するタイミングがわかりにくい」: a Master-Duel-like phase track on the right of the board
// (DP SP M1 BP M2 EP, current phase lit, whose turn), with big buttons for the phase moves the engine offers now
// (バトルフェイズへ / メイン2へ / ターンエンド). ターンエンド asks once more (second click within 3 s).
const MD_PHASES = [[0x01, "DP"], [0x02, "SP"], [0x04, "M1"], [0xF8 & ~0x100, "BP"], [0x100, "M2"], [0x200, "EP"]];
const MD_PHASE_BTN = { Battle: "バトルフェイズへ", Main2: "メインフェイズ2へ", End: "ターンエンド" };
let mdEndArmedUntil = 0;
let mdEndArmTimer = null;

function mdIsEndArmed() {
  return Date.now() < mdEndArmedUntil;
}

function mdClickEndPhase(actionIndex, state) {
  if (Date.now() >= mdEndArmedUntil) {
    mdEndArmedUntil = Date.now() + 3000;
    clearTimeout(mdEndArmTimer);
    if (typeof render === "function" && currentState === state) render(state);
    else renderPhaseBar(state, canHumanOrReviewAct());
    mdEndArmTimer = setTimeout(() => {
      if (currentState === state && Date.now() >= mdEndArmedUntil) {
        if (typeof render === "function") render(state);
        else renderPhaseBar(state, canHumanOrReviewAct());
      }
    }, 3050);
    return;
  }
  mdEndArmedUntil = 0;
  clearTimeout(mdEndArmTimer);
  doStep(actionIndex);
}

function renderPhaseBar(state, actEnabled) {
  // 2026-12-02 layer review: the bar used to float (absolute) over the right edge of the board and covered the
  // 除外 boxes; it now sits in the board grid, in the empty cell right of the EX monster zones.
  const host = document.getElementById("duelGrid") || document.getElementById("arenaBoardHost");
  if (!host) return;
  let bar = document.getElementById("mdPhaseBar");
  if (!bar) {
    bar = document.createElement("div");
    bar.id = "mdPhaseBar";
    bar.className = "md-phase-bar";
  }
  if (bar.parentNode !== host) {
    const emz = host.querySelector(":scope > .emz-row");
    if (emz) emz.after(bar);
    else host.appendChild(bar);
  }
  bar.innerHTML = "";
  if (state.done) { bar.classList.add("hidden"); return; }
  bar.classList.remove("hidden");
  const mine = state.turn_player === state.viewer;
  const who = document.createElement("div");
  who.className = `md-phase-who ${mine ? "self" : "opp"}`;
  who.textContent = `T${state.turn_count} ${mine ? "自分のターン" : "相手のターン"}`;
  bar.appendChild(who);
  const track = document.createElement("div");
  track.className = "md-phase-track";
  for (const [mask, name] of MD_PHASES) {
    const p = document.createElement("div");
    p.className = "md-phase-step" + ((state.phase & mask) ? " current" : "");
    p.textContent = name;
    track.appendChild(p);
  }
  bar.appendChild(track);

  const phaseActs = (state.actions || []).filter((a) => a.kind === "phase");
  const inCmd = state.message === "select_idlecmd" || state.message === "select_battlecmd";
  if (actEnabled && inCmd && phaseActs.length) {
    const note = document.createElement("div");
    note.className = "md-phase-note";
    note.textContent = state.message === "select_idlecmd"
      ? (state.phase === 0x100 ? "メイン2：行動を終えたら↓" : "メイン1：行動を終えたら↓")
      : "バトル：攻撃を終えたら↓";
    bar.appendChild(note);
    for (const a of phaseActs) {
      const b = document.createElement("button");
      b.type = "button";
      const isEnd = a.phase === "End";
      const armed = isEnd && Date.now() < mdEndArmedUntil;
      b.className = `md-phase-btn ${isEnd ? "end" : "next"}${armed ? " armed" : ""}`;
      b.textContent = armed ? "もう一度押すとターンエンド" : (MD_PHASE_BTN[a.phase] || a.label);
      if (state.show_hint && a.prob !== null && a.prob !== undefined) b.title = `AI傾向 ${(a.prob * 100).toFixed(1)}%`;
      b.addEventListener("click", () => {
        if (isEnd) {
          mdClickEndPhase(a.index, state);
          return;
        }
        mdEndArmedUntil = 0;
        doStep(a.index);
      });
      bar.appendChild(b);
    }
  } else if (state.message === "select_chain" && state.chain_timing && state.chain_timing.phase_window && state.to_play === state.viewer) {
    const note = document.createElement("div");
    note.className = "md-phase-note timing";
    note.textContent = `⏱ ${state.chain_timing.label}：発動できます`;
    bar.appendChild(note);
  } else if (!mine && !state.done) {
    const note = document.createElement("div");
    note.className = "md-phase-note";
    note.textContent = state.to_play === state.viewer ? "相手ターン中の確認" : "相手が行動中…";
    bar.appendChild(note);
  }
}

// ---------------------------------------------------------------- phase change banner (2026-11-19)
// Every phase / turn change shows a short banner over the board (「相手のバトルフェイズ」), like Master Duel.
const MD_PHASE_FULL = { 0x01: "ドローフェイズ", 0x02: "スタンバイフェイズ", 0x04: "メインフェイズ1", 0x100: "メインフェイズ2", 0x200: "エンドフェイズ" };
let mdLastPhaseKey = "";
let mdPhaseBannerTimer = null;

function mdPhaseFullName(phase) {
  if (MD_PHASE_FULL[phase]) return MD_PHASE_FULL[phase];
  if (phase & 0xF8) return "バトルフェイズ";
  return "";
}

function renderPhaseBanner(state) {
  const host = document.getElementById("arenaBoardHost");
  if (!host || state.done) return;
  const name = mdPhaseFullName(state.phase);
  const key = `${state.session_id}:${state.turn_count}:${name}`;
  if (key === mdLastPhaseKey) return;
  const first = !mdLastPhaseKey || !mdLastPhaseKey.startsWith(state.session_id + ":");
  mdLastPhaseKey = key;
  if (first || !name) return;
  let b = document.getElementById("mdPhaseBanner");
  if (!b) {
    b = document.createElement("div");
    b.id = "mdPhaseBanner";
  }
  if (b.parentNode !== host) host.appendChild(b);
  const mine = state.turn_player === state.viewer;
  b.className = `md-phase-banner ${mine ? "self" : "opp"}`;
  b.textContent = `${mine ? "自分の" : "相手の"}${name}`;
  clearTimeout(mdPhaseBannerTimer);
  mdPhaseBannerTimer = setTimeout(() => b.classList.add("hidden"), 1400);
}

// ---------------------------------------------------------------- inline chain confirmation bar (Plan A, 2026-12-27)
// Instead of covering the board with a large modal on select_chain, activatable cards glow green on the board/hand
// and clicking one updates a fixed-height confirmation bar just above the player's hand.
let chainSelected = null; // { card, actions, key }
let chainBarStateKey = "";

function isBoardPickActive(state = currentState) {
  return !!state && !state.done && (state.message === "select_chain" || isSinglePickOnBoard(state))
    && typeof canHumanOrReviewAct === "function" && canHumanOrReviewAct();
}

// 2026-12-27: choosing ONE card when every candidate lies in a hand or on the field (targets, a discard): picked on the
// board like a chain answer. The large dialog stays for the deck / GY / banished / EX deck and for several cards.
function isSinglePickOnBoard(state) {
  if (state.message !== "select_card") return false;
  const ms = state.multi_select;
  if (Array.isArray(ms) && ms[2] > 1) return false;
  const picks = (state.actions || []).filter((a) => a.kind !== "cancel");
  return picks.length > 0 && picks.every((a) => !a.finish && a.spec_coord && ["hand", "mzone", "szone"].includes(a.spec_coord.zone));
}

// Who is asked, when one person moves both sides (検討).
function askedSeatChip(state) {
  return state.mode === "review" ? `<span class="seat-badge p${state.to_play}">${state.to_play === 0 ? "先攻" : "後攻"}</span> ` : "";
}

function chainCardId(card) {
  if (!card) return "";
  return `${card.controller}:${card.location}:${card.sequence}:${card.code || 0}`;
}

function isChainCardPicked(card, actionsForCard = []) {
  if (!chainSelected) return false;
  if (card && chainSelected.card && chainCardId(card) === chainCardId(chainSelected.card)) return true;
  if (actionsForCard.length && chainSelected.actions.length) {
    return actionsForCard.some((a) => chainSelected.actions.some((s) => s.index === a.index));
  }
  return false;
}

function syncChainPickedHighlight() {
  for (const t of document.querySelectorAll("#arenaBoardHost .card-tile.chain-cand")) {
    const picked = !!(chainSelected && t.arenaCard && chainCardId(t.arenaCard) === chainCardId(chainSelected.card));
    t.classList.toggle("chain-picked", picked);
  }
}

function selectChainCard(card, actionsForCard) {
  if (!currentState || !isBoardPickActive(currentState) || !actionsForCard || !actionsForCard.length) return;
  chainSelected = { card, actions: actionsForCard, key: `${currentState.session_id}:${currentState.state_version}` };
  syncChainPickedHighlight();
  renderChainBar(currentState, canHumanOrReviewAct(), !!currentState.show_hint);
  const goBtn = document.querySelector("#arenaChainBar .chain-bar-go");
  if (goBtn) goBtn.focus();
}

function clearChainSelection() {
  if (!chainSelected) return;
  chainSelected = null;
  syncChainPickedHighlight();
  if (currentState) renderChainBar(currentState, canHumanOrReviewAct(), !!currentState.show_hint);
}

function renderChainBar(state, actEnabled, showHint) {
  const bar = document.getElementById("arenaChainBar");
  const host = document.getElementById("arenaBoardHost");
  if (!bar) return;

  const stateKey = `${state.session_id}:${state.state_version}`;
  if (stateKey !== chainBarStateKey) {
    chainBarStateKey = stateKey;
    chainSelected = null;
  }

  const active = isBoardPickActive(state) && actEnabled;
  if (host) host.classList.toggle("chain-selecting", active);
  bar.classList.toggle("active", active);
  bar.classList.toggle("idle", !active);

  const chain = state.chain || [];
  if (!active) {
    if (chain.length > 0) {
      const linksHtml = chain.map((c) => {
        const who = c.player === state.viewer ? "自分" : "相手";
        const tg = (c.targets || []).length ? ` 🎯${c.targets.map((t) => escapeHtml(t.name)).join("・")}` : "";
        return `<span class="cb-cl">CL${c.link}</span>${who}「${escapeHtml(c.name)}」${tg}`;
      }).join(" → ");
      bar.innerHTML = `<div class="cb-tx"><div class="cb-q">チェーン処理中</div><div class="cb-d">${linksHtml}</div></div>`;
    } else if (state.done) {
      bar.innerHTML = `<div class="cb-tx"><div class="cb-d">対局終了（履歴やグラフから局面を振り返れます）</div></div>`;
    } else if (state.to_play_ctrl === "ai") {
      bar.innerHTML = `<div class="cb-tx"><div class="cb-d">T${state.turn_count} ${escapeHtml(state.phase_name)} — ${state.mode === "spectate" ? "AI観戦中" : "相手AIが行動中…"}</div></div>`;
    } else {
      bar.innerHTML = `<div class="cb-tx"><div class="cb-d">T${state.turn_count} ${escapeHtml(state.phase_name)} — ${typeof reviewLocked === "function" && reviewLocked() ? "閲覧中（「操作」をONにすると手を選べます）" : "光っているカードを押して行動を選んでください"}</div></div>`;
    }
    // A question that is answered elsewhere (a place on the board, or the folded dialog) is still named here.
    const placing = state.message === "select_place" || state.message === "select_disfield";
    if (actEnabled && (placing || MD_DIALOG_MESSAGES.has(state.message))) {
      const q = placing ? "＋ の場所から、置く場所を選んでください" : (state.select_hint || state.message_title || "選択してください");
      const d = placing ? (state.message_title || "") : "選択画面をしまっています";
      const chainHtml = chain.length ? `<span class="cb-cl">CL${chain[chain.length - 1].link}</span>${escapeHtml(chain[chain.length - 1].name)}` : escapeHtml(d);
      bar.innerHTML = `<div class="cb-tx"><div class="cb-q">${askedSeatChip(state)}${escapeHtml(q)}</div><div class="cb-d">${chainHtml}</div></div>`;
      const no = (state.actions || []).find((a) => a.kind === "cancel");
      if (no) {
        const btns = document.createElement("div");
        btns.className = "cb-btns";
        const b = document.createElement("button");
        b.type = "button";
        b.className = "cb-btn";
        b.textContent = no.label || "選ばない";
        b.addEventListener("click", () => doStep(no.index));
        btns.appendChild(b);
        bar.appendChild(btns);
      }
    }
    return;
  }

  const actions = state.actions || [];
  const cancelAct = actions.find((a) => a.kind === "cancel" || a.act === "Cancel");
  const actList = actions.filter((a) => a.kind !== "cancel" && a.act !== "Cancel");
  const timing = state.chain_timing || {};
  const lastLink = chain.length > 0 ? chain[chain.length - 1] : null;
  const isPick = state.message !== "select_chain"; // one card on the board, not an effect

  // Selected card confirmation state
  if (chainSelected && chainSelected.actions.length > 0) {
    const card = chainSelected.card;
    const cActs = chainSelected.actions;
    const code = (card && card.code) || cActs[0].code || 0;
    const name = (card && card.name) || cActs[0].card_name || "カード";
    const against = lastLink
      ? `（<span class="cb-cl">CL${lastLink.link}</span>${escapeHtml(lastLink.name)}に対して）`
      : (timing.label ? `（${escapeHtml(timing.label)}）` : "");
    const thumbHtml = code
      ? `<img class="cb-thumb" src="/card-images/${code}.jpg" alt="" onerror="this.style.display='none'" />`
      : "";

    bar.innerHTML = "";
    if (thumbHtml) bar.insertAdjacentHTML("beforeend", thumbHtml);

    const tx = document.createElement("div");
    tx.className = "cb-tx";
    if (cActs.length === 1) {
      const a = cActs[0];
      const eff = (a.effect_text && a.effect_text !== name) ? a.effect_text : "効果を発動";
      tx.innerHTML = isPick
        ? `<div class="cb-q">${escapeHtml(name)}</div><div class="cb-d">${escapeHtml(a.zone_label || "")}</div>`
        : `<div class="cb-q">${escapeHtml(name)}</div><div class="cb-d">${escapeHtml(eff)}${against}</div>`;
    } else {
      tx.innerHTML = `<div class="cb-q">${escapeHtml(name)}</div><div class="cb-d">発動する効果を選んでください${against}</div>`;
    }
    bar.appendChild(tx);

    const btns = document.createElement("div");
    btns.className = "cb-btns";
    const backBtn = document.createElement("button");
    backBtn.type = "button";
    backBtn.className = "cb-btn";
    backBtn.innerHTML = `やめる<kbd>Esc</kbd>`;
    backBtn.addEventListener("click", () => clearChainSelection());
    btns.appendChild(backBtn);

    if (cActs.length === 1) {
      const a = cActs[0];
      const pct = showHint && a.prob !== null && a.prob !== undefined ? ` (${Math.round(a.prob * 100)}%)` : "";
      const goBtn = document.createElement("button");
      goBtn.type = "button";
      goBtn.className = "cb-btn go chain-bar-go";
      goBtn.innerHTML = `${isPick ? "これに決める" : "発動する"}${pct}<kbd>Enter</kbd>`;
      goBtn.addEventListener("click", () => { chainSelected = null; doStep(a.index); });
      btns.appendChild(goBtn);
    } else {
      for (let i = 0; i < cActs.length; i++) {
        const a = cActs[i];
        const eff = (a.effect_text && a.effect_text !== name) ? a.effect_text : `効果${i + 1}`;
        const pct = showHint && a.prob !== null && a.prob !== undefined ? ` ${Math.round(a.prob * 100)}%` : "";
        const goBtn = document.createElement("button");
        goBtn.type = "button";
        goBtn.className = "cb-btn go" + (i === 0 ? " chain-bar-go" : "");
        goBtn.textContent = `${eff}${pct}`;
        goBtn.title = a.label;
        goBtn.addEventListener("click", () => { chainSelected = null; doStep(a.index); });
        btns.appendChild(goBtn);
      }
    }
    bar.appendChild(btns);
    return;
  }

  // Unselected chain prompt state
  bar.innerHTML = "";
  if (lastLink && lastLink.code) {
    bar.insertAdjacentHTML("beforeend", `<img class="cb-thumb" src="/card-images/${lastLink.code}.jpg" alt="" onerror="this.style.display='none'" />`);
  }

  const tx = document.createElement("div");
  tx.className = "cb-tx";
  const qText = isPick
    ? `${state.select_hint_is_target ? "🎯 " : ""}${state.select_hint || state.message_title || "カードを1枚選んでください"}`
    : lastLink
    ? "この効果に返しますか？"
    : (timing.phase_window ? "発動するカードはありますか？" : (timing.label ? `${timing.label}：発動しますか？` : "発動するカードはありますか？"));
  let dHtml = "";
  if (lastLink) {
    const who = lastLink.player === state.viewer ? "自分" : "相手";
    const eff = lastLink.effect_text ? `：${escapeHtml(lastLink.effect_text)}` : "";
    const tg = (lastLink.targets || []).length
      ? ` <span class="cb-tgt">🎯${lastLink.targets.map((t) => escapeHtml(t.name)).join("・")}</span>`
      : "";
    dHtml = `<span class="cb-cl">CL${lastLink.link}</span>${who}「${escapeHtml(lastLink.name)}」${eff}${tg}`;
  } else if (isPick) {
    dHtml = "光っているカードから選んでください";
  } else {
    dHtml = escapeHtml(timing.label || `T${state.turn_count} ${state.phase_name}`);
  }
  tx.innerHTML = `<div class="cb-q">${askedSeatChip(state)}${escapeHtml(qText)}</div><div class="cb-d">${dHtml}</div>`;

  // Off-board candidates (EX deck, deck, or actions without board coord) get quick buttons right in the bar
  const offBoard = actList.filter((a) => !a.spec_coord || a.spec_coord.zone === "deck"
    || (a.spec_coord.zone === "extra" && a.spec_coord.owner !== state.viewer)); // the own EX deck lies open under the hand
  if (offBoard.length > 0) {
    const chips = document.createElement("div");
    chips.className = "cb-offboard";
    for (const a of offBoard) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "cb-chip";
      const pct = showHint && a.prob !== null && a.prob !== undefined ? ` ${Math.round(a.prob * 100)}%` : "";
      chip.textContent = `${a.zone_label ? a.zone_label + ": " : ""}${a.card_name || a.label}${pct}`;
      chip.title = a.label;
      chip.addEventListener("click", () => {
        selectChainCard({ code: a.code, name: a.card_name || a.label, controller: state.to_play, location: 0, sequence: -1 }, [a]);
      });
      chips.appendChild(chip);
    }
    tx.appendChild(chips);
  }
  bar.appendChild(tx);

  const btns = document.createElement("div");
  btns.className = "cb-btns";
  if (!isPick && !lastLink && cancelAct && typeof skipChainThisTurn === "function") {
    const skipBtn = document.createElement("button");
    skipBtn.type = "button";
    skipBtn.className = "cb-btn sm";
    skipBtn.textContent = "このターンは聞かない";
    skipBtn.title = "このターンの間、チェーンが無い時の確認を自動でスキップします（相手の効果へのチェーンは引き続き確認します）";
    skipBtn.addEventListener("click", () => skipChainThisTurn(state, cancelAct));
    btns.appendChild(skipBtn);
  }
  if (cancelAct) {
    const noBtn = document.createElement("button");
    noBtn.type = "button";
    noBtn.className = "cb-btn chain-bar-no";
    const noLabel = isPick ? "選ばない" : lastLink ? "チェーンしない" : "発動しない";
    noBtn.innerHTML = `${noLabel}<kbd>N</kbd>`;
    noBtn.addEventListener("click", () => doStep(cancelAct.index));
    btns.appendChild(noBtn);
  }
  bar.appendChild(btns);
}
