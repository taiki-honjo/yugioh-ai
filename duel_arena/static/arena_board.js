function mountDuelBoard(host) { host.innerHTML = '\n      <div id="winnerBanner" class="winner-banner hidden"></div>\n\n      <!-- Top Player -->\n      <div class="player-bar top-bar" id="topPlayerBar"></div>\n      <div class="hand-row top-hand" id="topHand"></div>\n\n      <div class="duel-grid" id="duelGrid">\n        <div class="zone-row" id="topSRow"></div>\n        <div class="zone-row" id="topMRow"></div>\n\n        <div class="emz-row">\n          <div class="emz-side-info" id="topPileBar"></div>\n          <div class="emz-slots" id="emzSlots"></div>\n          <div class="emz-side-info" id="bottomPileBar"></div>\n        </div>\n\n        <div class="zone-row" id="bottomMRow"></div>\n        <div class="zone-row" id="bottomSRow"></div>\n      </div>\n\n      <div class="hand-row bottom-hand" id="bottomHand"></div>\n      <div class="player-bar bottom-bar" id="bottomPlayerBar"></div>\n    '; }
function escapeHtml(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

// Left panel closed: the card text was unreachable (review 2026-12-03). A floating copy of the detail is shown while a
// card is hovered (it never takes clicks).
let floatInspectorTimer = null;
function syncFloatInspector(show) {
  let f = document.getElementById("floatInspector");
  // shown when the left panel is closed, or covered by a card list / the choice dialog (narrow screens, touch)
  const listOpen = !el("pileModal").classList.contains("hidden");
  const covered = document.body.classList.contains("hide-left") || listOpen
    || (window.innerWidth <= 1120 && !!document.querySelector("#mdPrompt:not(.hidden)"));
  if (!covered) { if (f) f.classList.add("hidden"); return; }
  if (!f) {
    f = document.createElement("div");
    f.id = "floatInspector";
    f.className = "float-inspector hidden";
    f.title = "長い効果はここでスクロールできます";
    f.addEventListener("mouseleave", (ev) => { if (ev.pointerType !== "touch") f.classList.add("hidden"); });
    f.addEventListener("click", (ev) => { if (ev.target.closest(".fi-close")) f.classList.add("hidden"); });
    // review 4: on touch screens there is no mouseleave; a tap anywhere else (except another card) closes it
    document.addEventListener("pointerdown", (ev) => {
      if (f.classList.contains("hidden") || f.contains(ev.target) || ev.target.closest(".card-tile, .md-card")) return;
      f.classList.add("hidden");
    }, true);
    document.body.appendChild(f);
  }
  clearTimeout(floatInspectorTimer);
  if (show) {
    f.innerHTML = `<button type="button" class="fi-close" title="閉じる（Esc）">✕</button>` + el("inspectorBody").innerHTML;
    f.scrollTop = 0;
    f.classList.remove("hidden");
  } else if (!f.matches(":hover")) {
    floatInspectorTimer = setTimeout(() => { if (!f.matches(":hover")) f.classList.add("hidden"); }, 350);
  }
}

function showInspector(card) {
  const box = el("inspectorBody");
  if (!box) return;
  setTimeout(() => syncFloatInspector(!!card), 0);
  if (!card || !card.visible || !card.code) {
    box.classList.add("empty");
    box.innerHTML = card
      ? `<div class="insp-title">裏向きカード</div><div class="insp-desc">非公開情報のため内容は確認できません（観戦・検討モードまたは終局後に公開できます）。</div>`
      : "盤面や手札のカードにマウスを合わせるかクリックすると詳細が表示されます。";
    return;
  }
  box.classList.remove("empty");
  const tags = [];
  const face = cardFaceState(card);
  if (face && face.cls === "face-down-card") tags.push(`${face.long}（相手には見えていません）`);
  else if (face) tags.push(face.long);
  else if ([ARENA_LOC.MZONE, ARENA_LOC.SZONE].includes(Number(card.location))) tags.push("表側表示");
  if (card.type_label) tags.push(card.type_label);
  if (card.attribute) tags.push(`${card.attribute}属性`);
  if (card.race) tags.push(card.race);
  if (card.link_rating) tags.push(`LINK-${card.link_rating}`);
  else if (card.rank) tags.push(`ランク${card.rank}`);
  else if (card.level > 0) {
    tags.push(card.frame === "link" ? `LINK-${card.level}` : card.frame === "xyz" ? `★${card.level}` : `Lv.${card.level}`);
  }
  // trap monsters in the monster zone have stats too (base_atk is only set for face-up monsters on the field)
  if (card.atk !== null && card.atk !== undefined && ((card.frame !== "spell" && card.frame !== "trap") || card.base_atk !== undefined)) {
    const atkStr = card.atk < 0 ? "?" : card.atk;
    const defStr = card.frame === "link" ? "-" : card.def < 0 ? "?" : card.def;
    if (card.base_atk === undefined) {
      tags.push(`ATK ${atkStr} / DEF ${defStr}`);
    } else {
      const eb = arenaEffectBase.get(`${card.controller}:${card.location}:${card.sequence}:${card.code}`) || {};
      tags.push(statTitle("攻撃力", card.atk, card.atk_by_effect ? eb.atk : card.base_atk, card.atk_by_effect));
      if (card.frame !== "link" && !card.link_rating) tags.push(statTitle("守備力", card.def, card.def_by_effect ? eb.def : card.base_def, card.def_by_effect));
    }
  }
  if (card.disabled) tags.push("効果無効");
  if (card.equip_target) tags.push(`装備先：${card.equip_target.name}`);
  if (card.owner_seat !== undefined) tags.push("持ち主は相手（コントロール奪取中）");
  for (const c of card.counters || []) tags.push(`${c.name}×${c.count}`);
  if ((card.materials || []).length) tags.push(`素材${card.materials.length}：${card.materials.map((m) => m.name).join("、")}`);
  box.innerHTML = `
    <div class="insp-title frame-${card.frame}">${escapeHtml(card.name)}</div>
    <div class="insp-meta">${tags.map((t) => `<span class="insp-tag">${escapeHtml(t)}</span>`).join("")}</div>
    <div class="insp-desc">${escapeHtml(card.desc || "")}</div>
  `;
}

// ---- ATK / DEF changes (user 2026-12-03: カードの効果で攻撃力や守備力が変わったときにわかりやすく、ニビルトークンも) ----
// Each value of a face-up monster is coloured on its own: green = above its original value, red = below, blue = a
// printed 「?」 whose value an effect decided (ニビルのトークン等). When a value changes while the game moves on, the
// card flashes and shows the change (「攻+500」) for a moment.
let arenaPrevStats = new Map();
let arenaStatAnimate = false;
let arenaStatCtx = { session: null, step: -1 };

function statClass(cur, base, byEffect) {
  if (cur === null || cur === undefined) return "";
  if (byEffect) {
    // base = the value the card had when it was first seen on the field (e.g. ニビルのトークン 2500)
    if (base === null || base === undefined || cur === base) return "stat-effect";
    return cur > base ? "stat-up" : "stat-down";
  }
  if (base === null || base === undefined) return "";
  return cur > base ? "stat-up" : cur < base ? "stat-down" : "";
}
let arenaEffectBase = new Map(); // place:code -> {atk, def} first seen, for printed 「?」 monsters
let arenaStatChanged = false;    // a value changed in the last board render (app.js waits longer before the AI moves)

function statTitle(label, cur, base, byEffect) {
  if (cur === null || cur === undefined) return "";
  const v = (x) => (x < 0 ? "?" : x);
  if (byEffect && (base === null || base === undefined || base === cur)) return `${label} ${v(cur)}（元々「?」・効果で決まった値）`;
  if (byEffect) return `${label} ${v(cur)}（元々「?」・効果で決まった${v(base)}より${cur - base > 0 ? "+" : ""}${cur - base}）`;
  if (base === null || base === undefined || base === cur) return `${label} ${v(cur)}`;
  const d = cur - base;
  return `${label} ${v(cur)}（元々${v(base)}より${d > 0 ? "+" : ""}${d}）`;
}

function buildStatsEl(card, tile) {
  const monsterOnField = card.base_atk !== undefined;
  if (!monsterOnField) {
    const txt = formatStatsMini(card);
    if (!txt) return null;
    const st = document.createElement("div");
    st.className = "card-stats-txt";
    st.textContent = txt;
    return st;
  }
  const st = document.createElement("div");
  st.className = "card-stats-txt stats-split";
  const v = (x) => (x === null || x === undefined ? "-" : x < 0 ? "?" : x);
  const ekey = `${card.controller}:${card.location}:${card.sequence}:${card.code}`;
  if ((card.atk_by_effect || card.def_by_effect) && !arenaEffectBase.has(ekey)) arenaEffectBase.set(ekey, { atk: card.atk, def: card.def });
  const eb = arenaEffectBase.get(ekey) || {};
  const atkBase = card.atk_by_effect ? eb.atk : card.base_atk;
  const defBase = card.def_by_effect ? eb.def : card.base_def;
  const atkCls = statClass(card.atk, atkBase, card.atk_by_effect);
  const isLink = card.frame === "link" || !!card.link_rating;
  const defCls = isLink ? "" : statClass(card.def, defBase, card.def_by_effect);
  st.innerHTML = isLink
    ? `<span class="${atkCls}">${v(card.atk)}</span>`
    : `<span class="${atkCls}">${v(card.atk)}</span><span class="sep">/</span><span class="${defCls}">${v(card.def)}</span>`;
  st.title = [statTitle("攻撃力", card.atk, atkBase, card.atk_by_effect),
              isLink ? "" : statTitle("守備力", card.def, defBase, card.def_by_effect)].filter(Boolean).join("\n");
  // flash + 「攻+500」 when the value changed since the last decision shown
  if (arenaStatAnimate && tile) {
    const prev = arenaPrevStats.get(`${card.controller}:${card.location}:${card.sequence}:${card.code}`);
    if (prev) {
      const parts = [];
      if (prev.atk !== card.atk && card.atk !== null && prev.atk !== null) parts.push(["攻", card.atk - prev.atk]);
      if (!isLink && prev.def !== card.def && card.def !== null && prev.def !== null) parts.push(["守", card.def - prev.def]);
      if (parts.length) {
        tile.classList.add("stat-changed");
        arenaStatChanged = true;
        const pop = document.createElement("div");
        const up = parts.every(([, d]) => d > 0), down = parts.every(([, d]) => d < 0);
        pop.className = `stat-delta ${up ? "up" : down ? "down" : "mixed"}`;
        pop.innerHTML = parts.map(([k, d]) => `<div>${k}${d > 0 ? "+" : ""}${d}</div>`).join(""); // one line each: fits the card
        tile.appendChild(pop);
      }
    }
  }
  return st;
}

function formatStatsMini(card) {
  if (!card.visible || !card.code) return "";
  if ((card.frame === "spell" || card.frame === "trap") && card.base_atk === undefined) {
    return card.type_label ? card.type_label.replace("魔法", "魔").replace("罠", "罠") : "";
  }
  if (card.atk === null || card.atk === undefined) return "";
  const a = card.atk < 0 ? "?" : card.atk;
  if (card.frame === "link") return `A:${a} L${card.link_rating || card.level}`;
  const d = card.def < 0 ? "?" : card.def;
  return `${a}/${d}`;
}

// 2026-12-02 (user: リプレイを見る・振り返る時はプレイヤーの操作をできないように。できるようにするのはギミック程度で):
// review mode is locked by default (no moves / branches, no AI moves); the "操作" chip unlocks it. Reset per session.
let reviewOpsEnabled = false;
function reviewLocked() {
  return !!currentState && currentState.mode === "review" && !reviewOpsEnabled;
}

function canHumanOrReviewAct() {
  if (!currentState || currentState.done || busy) return false;
  if (reviewLocked()) return false;
  return currentState.to_play_ctrl === "human" || currentState.mode === "review";
}

const loadedCardImages = new Set();
const missingCardImages = new Set();

function createCardTile(card, actionsForCard = [], showHint = true) {
  const tile = document.createElement("div");
  const isVisible = Boolean(card.visible && card.code);
  const frame = isVisible ? card.frame : "facedown";
  tile.className = `card-tile frame-${frame}`;
  tile.arenaCard = card;
  if (card.defense_pos) tile.classList.add("defense");
  if (isVisible) tile.title = card.name;

  if (isVisible && card.has_image !== false && !missingCardImages.has(card.code)) {
    if (loadedCardImages.has(card.code)) {
      tile.classList.add("has-image");
    }
    const img = document.createElement("img");
    img.className = "card-img";
    img.src = `/card-images/${card.code}.jpg`;
    img.alt = card.name || "";
    img.draggable = false;
    img.addEventListener("load", () => {
      loadedCardImages.add(card.code);
      tile.classList.add("has-image");
    });
    img.addEventListener("error", () => {
      missingCardImages.add(card.code);
      tile.classList.remove("has-image");
      img.remove();
    });
    tile.appendChild(img);
  }

  const nameDiv = document.createElement("div");
  nameDiv.className = "card-name-txt";
  nameDiv.textContent = isVisible ? card.name : "CARD";
  tile.appendChild(nameDiv);

  const statsEl = buildStatsEl(card, tile);
  if (statsEl) tile.appendChild(statsEl);
  // level / rank / link of face-up monsters on the field (review 2: needed for Synchro / Xyz maths)
  if (card.base_atk !== undefined) {
    const lv = document.createElement("div");
    lv.className = "card-badge-level";
    if (card.link_rating) { lv.textContent = `L${card.link_rating}`; lv.title = `リンク${card.link_rating}`; }
    else if (card.rank) { lv.textContent = `☆${card.rank}`; lv.title = `ランク${card.rank}`; lv.classList.add("rank"); }
    else if (card.level) { lv.textContent = `★${card.level}`; lv.title = `レベル${card.level}`; }
    if (lv.textContent) tile.appendChild(lv);
  }
  if (card.owner_seat !== undefined) {
    const ob = document.createElement("div");
    ob.className = "card-badge-owner";
    ob.textContent = "奪";
    ob.title = "相手のカードをコントロールしています（持ち主は相手）";
    tile.appendChild(ob);
  }
  if (card.equip_target) {
    const eb = document.createElement("div");
    eb.className = "card-badge-equip";
    eb.textContent = "装備";
    eb.title = `装備先：${card.equip_target.name}`;
    tile.appendChild(eb);
    const key = (c) => `${c.controller}:${c.location}:${c.sequence}`;
    const want = key(card.equip_target);
    tile.addEventListener("mouseenter", () => {
      for (const t of document.querySelectorAll("#duelGrid .card-tile")) if (t.arenaCard && key(t.arenaCard) === want) t.classList.add("equip-target-hl");
    });
    tile.addEventListener("mouseleave", () => {
      for (const t of document.querySelectorAll(".equip-target-hl")) t.classList.remove("equip-target-hl");
    });
  }
  if (card.disabled) {
    const nb = document.createElement("div");
    nb.className = "card-badge-negated";
    nb.textContent = "無効";
    nb.title = "効果が無効になっています";
    tile.appendChild(nb);
  }
  if ((card.counters || []).length) {
    const cb = document.createElement("div");
    cb.className = "card-badge-counter";
    cb.textContent = card.counters.map((c) => `●${c.count}`).join(" ");
    cb.title = card.counters.map((c) => `${c.name}×${c.count}`).join("、");
    tile.appendChild(cb);
  }

  if (card.materials && card.materials.length > 0) {
    const mat = document.createElement("div");
    mat.className = "card-badge-mat";
    mat.textContent = `X${card.materials.length}`;
    tile.appendChild(mat);
  }

  const chainSelecting = typeof isBoardPickActive === "function" && isBoardPickActive();
  if (actionsForCard.length > 0) {
    tile.classList.add("actionable");
    if (chainSelecting) {
      tile.classList.add("chain-cand");
      if (typeof isChainCardPicked === "function" && isChainCardPicked(card, actionsForCard)) {
        tile.classList.add("chain-picked");
      }
      const probs = actionsForCard.map((a) => a.prob).filter((p) => p !== null && p !== undefined);
      if (showHint && probs.length) {
        const pb = document.createElement("div");
        pb.className = "card-badge-prob";
        pb.textContent = `${Math.round(Math.max(...probs) * 100)}%`;
        tile.appendChild(pb);
      } else {
        const badge = document.createElement("div");
        badge.className = "card-badge-act chain-act";
        badge.textContent = actionsForCard.length > 1 ? `${actionsForCard.length}` : "発動";
        tile.appendChild(badge);
      }
    } else {
      if (showHint && actionsForCard.some((a) => a.is_ai_top)) {
        tile.classList.add("ai-recommended");
      }
      const badge = document.createElement("div");
      badge.className = "card-badge-act";
      badge.textContent = actionsForCard.length > 1 ? `${actionsForCard.length}` : "★";
      tile.appendChild(badge);
    }
  }

  // 2026-12-02 (user: カードが裏向きなのか表向きなのかがわからない): your own set cards (and both players' in spectate /
  // public review) were drawn exactly like face-up cards. Face-down cards on the field / banished now get a dimmed
  // image over the card-back pattern and a label; a face-up card in the EX deck (pendulum) gets 「表側」.
  const face = cardFaceState(card);
  if (face) {
    tile.classList.add(face.cls);
    const fb = document.createElement("div");
    fb.className = "card-face-badge";
    fb.textContent = face.label;
    tile.appendChild(fb);
    tile.title = `${isVisible ? card.name : "裏向きカード"}（${face.long}）`;
  }

  tile.addEventListener("mouseenter", () => showInspector(card));
  tile.addEventListener("mouseleave", () => syncFloatInspector(false));
  tile.addEventListener("click", (ev) => {
    ev.stopPropagation();
    showInspector(card);
    if (typeof onArenaCardClick === "function") { onArenaCardClick(card); return; }
    if (actionsForCard.length > 0 && canHumanOrReviewAct()) {
      if (typeof isBoardPickActive === "function" && isBoardPickActive() && typeof selectChainCard === "function") {
        el("pileModal").classList.add("hidden");
        selectChainCard(card, actionsForCard);
        return;
      }
      openCardPopover(tile, card, actionsForCard, showHint);
    }
  });
  if (typeof mdAttachCardGestures === "function") mdAttachCardGestures(tile, card, actionsForCard, showHint);
  if (typeof mdDecorateTile === "function") mdDecorateTile(tile, card);
  return tile;
}

const ARENA_LOC = { MZONE: 0x04, SZONE: 0x08, REMOVED: 0x20, EXTRA: 0x40 };
const ARENA_POS_FACEDOWN = 0x0a; // POS_FACEDOWN_ATTACK | POS_FACEDOWN_DEFENSE

function cardFaceState(card) {
  const loc = Number(card.location) || 0;
  const down = (Number(card.position) & ARENA_POS_FACEDOWN) !== 0;
  if (down && loc === ARENA_LOC.MZONE) return { cls: "face-down-card", label: "裏守備", long: "裏側守備表示" };
  if (down && loc === ARENA_LOC.SZONE) return { cls: "face-down-card", label: "セット", long: "裏側でセット" };
  if (down && loc === ARENA_LOC.REMOVED) return { cls: "face-down-card", label: "裏側", long: "裏側で除外" };
  if (!down && loc === ARENA_LOC.EXTRA && card.visible) return { cls: "face-up-extra", label: "表側", long: "表側でEXデッキ" };
  return null;
}

function closePopover() {
  el("cardPopover").classList.add("hidden");
}

function openCardPopover(anchorEl, card, actions, showHint) {
  const pop = el("cardPopover");
  pop.innerHTML = "";
  const title = document.createElement("div");
  title.className = "pop-title";
  title.textContent = card.visible && card.code ? card.name : "裏向きカード";
  pop.appendChild(title);

  for (const act of actions) {
    const btn = document.createElement("button");
    btn.className = "action-btn";
    if (showHint && act.is_ai_top) btn.classList.add("ai-top");
    const probHtml =
      showHint && act.prob !== null && act.prob !== undefined
        ? `<span class="action-prob">${(act.prob * 100).toFixed(1)}%</span>`
        : "";
    const shortLbl = typeof mdShortLabel === "function" ? mdShortLabel(act) : act.label;
    btn.innerHTML = `<span>${escapeHtml(shortLbl)}</span>${probHtml}`;
    btn.title = act.label;
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      closePopover();
      el("pileModal").classList.add("hidden"); // chosen from the EX deck / GY / banished list: close the list too
      doStep(act.index);
    });
    pop.appendChild(btn);
  }

  const rect = anchorEl.getBoundingClientRect();
  pop.classList.remove("hidden");
  pop.classList.add("md-style");
  // Master Duel style: the menu sits just above the card, centred on it (below it when there is no room).
  let top = rect.top - pop.offsetHeight - 8;
  if (top < 54) top = Math.min(window.innerHeight - pop.offsetHeight - 12, rect.bottom + 8);
  const left = Math.max(8, Math.min(window.innerWidth - pop.offsetWidth - 12, rect.left + rect.width / 2 - pop.offsetWidth / 2));
  pop.style.top = `${top}px`;
  pop.style.left = `${left}px`;
}

function findActionsForCoord(actions, owner, zone, slot = null) {
  return actions.filter((a) => {
    const sc = a.spec_coord;
    if (!sc || sc.owner !== owner || sc.zone !== zone) return false;
    if (slot !== null && sc.slot !== slot) return false;
    return true;
  });
}

function findPlaceAction(actions, owner, zone, slot) {
  return actions.find(
    (a) => a.board_coord && a.board_coord.owner === owner && a.board_coord.zone === zone && a.board_coord.slot === slot
  );
}

function renderZoneSlot(container, owner, zone, slot, labelText, card, actions, showHint) {
  const div = document.createElement("div");
  div.className = "zone-slot";
  div.dataset.owner = owner;
  div.dataset.zone = zone;
  div.dataset.slot = slot;
  if (typeof mdAttachZoneDrop === "function") mdAttachZoneDrop(div, owner, zone, slot, showHint);
  if (typeof onArenaZoneClick === "function") div.addEventListener("click", () => onArenaZoneClick(owner, zone, slot));
  const placeAct = canHumanOrReviewAct() ? findPlaceAction(actions, owner, zone, slot) : null;
  if (placeAct) {
    div.classList.add("place-selectable");
    const pctNote =
      showHint && placeAct.prob !== null && placeAct.prob !== undefined
        ? ` (傾向 ${(placeAct.prob * 100).toFixed(1)}%)`
        : "";
    div.title = `${placeAct.label}${pctNote}`;
    div.addEventListener("click", () => doStep(placeAct.index));
  }

  if (card) {
    const cardActs = findActionsForCoord(actions, owner, zone, slot);
    div.appendChild(createCardTile(card, cardActs, showHint));
  } else {
    const lbl = document.createElement("span");
    lbl.className = "zone-slot-label";
    if (placeAct) { // 2026-12-27: a place you can choose says so (＋), with the AI's tendency under it
      const pct = showHint && placeAct.prob !== null && placeAct.prob !== undefined ? `${(placeAct.prob * 100).toFixed(0)}%` : labelText;
      lbl.innerHTML = `<b class="place-plus">＋</b>${escapeHtml(pct)}`;
    } else lbl.textContent = labelText;
    div.appendChild(lbl);
  }
  container.appendChild(div);
}

function renderSpacer(container) {
  const div = document.createElement("div");
  div.className = "zone-slot spacer";
  container.appendChild(div);
}

function renderPlayerBar(barEl, seat, pData, isTurnPlayer, isToPlay, actions, showHint) {
  const seatLabel = seat === 0 ? "先攻" : "後攻";
  const ctrlLabel = pData.ctrl_label ?? (pData.ctrl === "human" ? "人間" : "AI");
  const gActs = findActionsForCoord(actions, seat, "grave");
  const rActs = findActionsForCoord(actions, seat, "removed");
  const xActs = findActionsForCoord(actions, seat, "extra");

  const canAct = canHumanOrReviewAct();
  barEl.className = `player-bar ${isToPlay ? "active-turn" : ""}`;
  barEl.innerHTML = `
    <div class="player-meta">
      <span class="seat-badge p${seat}">${seatLabel} (${ctrlLabel})</span>
      <strong>${escapeHtml(pData.deck_name)}</strong>
      <span class="lp-display">LP ${pData.lp}</span>
      ${isTurnPlayer ? '<span class="insp-tag" style="color:#fde047;border-color:#ca8a04;">ターン中</span>' : ""}
      ${isToPlay ? '<span class="insp-tag" style="color:#34d399;border-color:#10b981;">選択中</span>' : ""}
    </div>
    <div class="pile-chips">
      <span class="pile-btn" style="cursor:default;">山札 ${pData.deck_count}</span>
      <button class="pile-btn ${canAct && xActs.length ? "actionable" : ""}" data-pile="extra">EX ${pData.extra.length}</button>
      <button class="pile-btn ${canAct && gActs.length ? "actionable" : ""}" data-pile="grave">墓地 ${pData.grave.length}</button>
      <button class="pile-btn ${canAct && rActs.length ? "actionable" : ""}" data-pile="removed">除外 ${pData.removed.length}</button>
    </div>
  `;

  barEl.querySelector('[data-pile="extra"]').addEventListener("click", () =>
    (typeof onArenaPileClick === "function" && onArenaPileClick(seat, "extra")) || openPileModal(`${seatLabel} EXデッキ (${pData.extra.length}枚)`, pData.extra, xActs, showHint)
  );
  barEl.querySelector('[data-pile="grave"]').addEventListener("click", () =>
    (typeof onArenaPileClick === "function" && onArenaPileClick(seat, "grave")) || openPileModal(`${seatLabel} 墓地 (${pData.grave.length}枚)`, pData.grave, gActs, showHint)
  );
  barEl.querySelector('[data-pile="removed"]').addEventListener("click", () =>
    (typeof onArenaPileClick === "function" && onArenaPileClick(seat, "removed")) || openPileModal(`${seatLabel} 除外 (${pData.removed.length}枚)`, pData.removed, rActs, showHint)
  );
}

function openPileModal(title, cards, zoneActions, showHint) {
  el("pileModalTitle").textContent = title;
  const grid = el("pileModalGrid");
  grid.innerHTML = "";
  if (cards.length === 0) {
    grid.innerHTML = `<div style="color:var(--muted);">カードはありません。</div>`;
  } else {
    for (const c of cards) {
      const cActs = zoneActions.filter((a) => a.spec_coord && a.spec_coord.slot === c.sequence);
      grid.appendChild(createCardTile(c, cActs, showHint));
    }
  }
  el("pileModal").classList.remove("over-dialog");
  el("pileModal").classList.remove("hidden");
}


function renderDuelBoard(state) {
 arenaStatChanged = false;
 arenaStatAnimate = state.session_id === arenaStatCtx.session && state.step_count > arenaStatCtx.step && state.step_count - arenaStatCtx.step <= 40;
 if (state.session_id !== arenaStatCtx.session || state.step_count !== arenaStatCtx.step) {
   const keepPrev = arenaStatAnimate;
   arenaStatCtx = { session: state.session_id, step: state.step_count };
   if (!keepPrev) { arenaPrevStats = new Map(); arenaEffectBase = new Map(); } // jumped: start over
 } else {
   arenaStatAnimate = false; // a re-render of the same position: nothing new to show
 }
 const showHint=!!state.show_hint, bottomSeat=state.viewer, topSeat=1-bottomSeat;
 const pBottom=state.players[String(bottomSeat)], pTop=state.players[String(topSeat)], actions=state.actions||[];
  // Player bars & Hands
  renderPlayerBar(el("topPlayerBar"), topSeat, pTop, state.turn_player === topSeat, !state.done && state.to_play === topSeat, actions, showHint);
  renderPlayerBar(el("bottomPlayerBar"), bottomSeat, pBottom, state.turn_player === bottomSeat, !state.done && state.to_play === bottomSeat, actions, showHint);

  const topHand = el("topHand");
  topHand.innerHTML = "";
  for (const c of pTop.hand) {
    topHand.appendChild(createCardTile(c, findActionsForCoord(actions, topSeat, "hand", c.sequence), showHint));
  }
  const bottomHand = el("bottomHand");
  bottomHand.innerHTML = "";
  for (const c of pBottom.hand) {
    bottomHand.appendChild(createCardTile(c, findActionsForCoord(actions, bottomSeat, "hand", c.sequence), showHint));
  }

  // Zones
  const topS = el("topSRow");
  topS.innerHTML = "";
  renderSpacer(topS);
  for (const s of [4, 3, 2, 1, 0]) renderZoneSlot(topS, topSeat, "szone", s, `S${s + 1}`, pTop.szone[s], actions, showHint);
  renderZoneSlot(topS, topSeat, "szone", 5, "FIELD", pTop.szone[5], actions, showHint);

  const topM = el("topMRow");
  topM.innerHTML = "";
  renderSpacer(topM);
  for (const m of [4, 3, 2, 1, 0]) renderZoneSlot(topM, topSeat, "mzone", m, `M${m + 1}`, pTop.mzone[m], actions, showHint);
  renderSpacer(topM);

  const emz = el("emzSlots");
  emz.innerHTML = "";
  const leftCard = pBottom.mzone[5] || pTop.mzone[6];
  // review fix: an empty EMZ belongs to whoever is choosing a zone (top seat = its slot 6 on the left, 5 on the right)
  const topPicks = (slot) => !!findPlaceAction(actions, topSeat, "mzone", slot) && !findPlaceAction(actions, bottomSeat, "mzone", slot === 6 ? 5 : 6);
  const leftOwner = pBottom.mzone[5] ? bottomSeat : pTop.mzone[6] ? topSeat : topPicks(6) ? topSeat : bottomSeat;
  renderZoneSlot(emz, leftOwner, "mzone", leftOwner === bottomSeat ? 5 : 6, "EMZ-L", leftCard, actions, showHint);

  const center = document.createElement("div");
  center.className = "turn-center-badge";
  center.innerHTML = `T${state.turn_count}<br>${escapeHtml(state.phase_name)}`;
  emz.appendChild(center);

  const rightCard = pBottom.mzone[6] || pTop.mzone[5];
  const rightOwner = pBottom.mzone[6] ? bottomSeat : pTop.mzone[5] ? topSeat : topPicks(5) ? topSeat : bottomSeat;
  renderZoneSlot(emz, rightOwner, "mzone", rightOwner === bottomSeat ? 6 : 5, "EMZ-R", rightCard, actions, showHint);

  const botM = el("bottomMRow");
  botM.innerHTML = "";
  renderSpacer(botM);
  for (const m of [0, 1, 2, 3, 4]) renderZoneSlot(botM, bottomSeat, "mzone", m, `M${m + 1}`, pBottom.mzone[m], actions, showHint);
  renderSpacer(botM);

  const botS = el("bottomSRow");
  botS.innerHTML = "";
  renderZoneSlot(botS, bottomSeat, "szone", 5, "FIELD", pBottom.szone[5], actions, showHint);
  for (const s of [0, 1, 2, 3, 4]) renderZoneSlot(botS, bottomSeat, "szone", s, `S${s + 1}`, pBottom.szone[s], actions, showHint);
  renderSpacer(botS);

  { // the values shown now = what the next position is compared with
    const present = new Set();
    for (const p of [pBottom, pTop]) for (const c of p.mzone || []) if (c) present.add(`${c.controller}:${c.location}:${c.sequence}:${c.code}`);
    for (const k of [...arenaEffectBase.keys()]) if (!present.has(k)) arenaEffectBase.delete(k);
    const next = new Map();
    for (const p of [pBottom, pTop]) for (const c of p.mzone || []) {
      if (c && c.base_atk !== undefined) next.set(`${c.controller}:${c.location}:${c.sequence}:${c.code}`, { atk: c.atk, def: c.def });
    }
    arenaPrevStats = next;
  }

  // review 2: who is attacking whom (attack declaration through damage calculation)
  const b = state.battle;
  if (b && b.attacker) {
    const find = (p) => [...document.querySelectorAll("#duelGrid .card-tile")].find((t) => t.arenaCard
      && t.arenaCard.controller === p.controller && t.arenaCard.location === p.location && t.arenaCard.sequence === p.sequence);
    const at = find(b.attacker);
    if (at) {
      at.classList.add("battle-attacker");
      const m = document.createElement("div");
      m.className = "battle-badge attacker";
      m.textContent = b.target ? "⚔ 攻撃" : "⚔ 直接攻撃";
      at.appendChild(m);
    }
    const tt = b.target ? find(b.target) : null;
    if (tt) {
      tt.classList.add("battle-target");
      const m = document.createElement("div");
      m.className = "battle-badge target";
      m.textContent = "攻撃対象";
      tt.appendChild(m);
    }
  }


}
