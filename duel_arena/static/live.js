/* Live External Duel Analysis Frontend */
const $ = (id) => document.getElementById(id);

const zoneNames = {
  hand: "手札",
  mzone: "モンスター",
  szone: "魔法・罠",
  grave: "墓地",
  removed: "除外",
  extra: "EXデッキ",
};

const fields = [
  "own_lp",
  "opp_lp",
  "turn",
  "phase",
  "own_first",
  "own_turn",
  "own_deck_count",
  "opp_deck_count",
  "opp_hand_count",
  "opp_extra_count",
];

let undoStack = [];
let cards = [];
let catalog = [];
let revision = 0;
let timer = null;
let searchTimer = null;
let searchVersion = 0;
let history = [];
let pickerMode = "self";
const liveCardMeta = new Map();
const storageKey = "ygo-live-input-v1";

function node(tag, text, className) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (className) e.className = className;
  return e;
}

function showError(msg) {
  const bar = $("errorBar");
  const text = $("error");
  if (!msg) {
    text.textContent = "";
    bar.classList.add("hidden");
    return;
  }
  text.textContent = msg;
  bar.classList.remove("hidden");
}

function setLastAction(msg) {
  const pill = $("lastAction");
  if (!msg) {
    pill.textContent = "";
    pill.classList.add("hidden");
    return;
  }
  pill.textContent = msg;
  pill.classList.remove("hidden");
}

async function api(path, body) {
  const opts = body
    ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
    : {};
  const res = await fetch(path, opts);
  const d = await res.json();
  if (!res.ok) throw Error(d.error || "通信に失敗しました");
  return d;
}

function cardThumb(c) {
  if (c.has_image === false) {
    return node("div", c.name, `choice-fallback frame-${c.frame || "effect"}`);
  }
  const img = node("img");
  img.src = `/card-images/${c.code}.jpg`;
  img.alt = c.name;
  img.loading = "lazy";
  img.onerror = () => {
    img.replaceWith(node("div", c.name, `choice-fallback frame-${c.frame || "effect"}`));
  };
  return img;
}

function data() {
  const d = {
    model_id: $("model").value,
    cards: cards.map((c) => {
      const r = { owner: c.owner, zone: c.zone, code: c.code, position: c.position };
      if (["mzone", "szone"].includes(c.zone)) r.slot = c.slot;
      for (const k of ["atk", "def", "disabled"]) {
        if (c[k] !== undefined) r[k] = c[k];
      }
      return r;
    }),
  };
  for (const f of fields) {
    d[f] = ["own_first", "own_turn"].includes(f)
      ? $(f).value === "true"
      : f === "phase"
      ? $(f).value
      : Number($(f).value);
  }
  return d;
}

function actionBackup() {
  return {
    cards: cards.map((c) => ({ ...c })),
    fields: Object.fromEntries(fields.map((f) => [f, $(f).value])),
  };
}

function pushUndo() {
  undoStack.push(actionBackup());
  if (undoStack.length > 30) undoStack.shift();
  $("undoAction").disabled = false;
}

function updateTopStatus() {
  const phaseLabel = $("phase").selectedOptions[0]?.textContent || "";
  const isOwn = $("own_turn").value === "true";
  const turnSide = isOwn ? "自分ターン" : "相手ターン";
  $("liveTopStatus").textContent = `Turn ${$("turn").value} / ${phaseLabel} / ${turnSide}`;
  $("selfTurn").classList.toggle("active", isOwn);
  $("selfTurn").classList.toggle("opp-active", false);
  $("opponentTurn").classList.toggle("opp-active", !isOwn);
  $("opponentTurn").classList.toggle("active", false);
}

function renderEvalGauge(value) {
  const fill = $("evalGaugeFill");
  if (value === null || value === undefined || !Number.isFinite(value)) {
    fill.style.left = "50%";
    fill.style.width = "0%";
    fill.style.background = "#64748b";
    return;
  }
  const mag = Math.min(50, Math.abs(value) * 50);
  if (value >= 0) {
    fill.style.left = "50%";
    fill.style.width = `${mag.toFixed(1)}%`;
    fill.style.background = "#3b82f6";
  } else {
    fill.style.left = `${(50 - mag).toFixed(1)}%`;
    fill.style.width = `${mag.toFixed(1)}%`;
    fill.style.background = "#ef4444";
  }
}

function changed() {
  updateTopStatus();
  renderVisualBoard();
  revision++;
  clearTimeout(timer);
  $("status").textContent = "入力変更あり";
  $("value").textContent = "未評価";
  renderEvalGauge(null);
  $("liveCandidates").innerHTML = `<div class="empty-hint">入力が変更されました。「評価を更新」または自動更新をお待ちください。</div>`;
  showError("");
  try {
    localStorage.setItem(
      storageKey,
      JSON.stringify({ deck: $("deck").value, data: data(), names: cards.map((c) => c.name) })
    );
  } catch {}
  if ($("auto").checked) {
    timer = setTimeout(analyze, 650);
  }
}

async function analyze() {
  clearTimeout(timer);
  const rev = revision;
  const body = data();
  $("status").textContent = "評価中…";
  showError("");
  try {
    const result = await api("/api/live/analyze", body);
    if (rev !== revision) return;
    renderLiveCandidates((result.candidates || []).slice(0, 3));
    $("value").textContent = `${result.value >= 0 ? "+" : ""}${result.value.toFixed(3)} / ${result.label}`;
    renderEvalGauge(result.value);
    $("status").textContent = `${result.model_id} · ${new Date().toLocaleTimeString()}`;

    const note = $("evalSubNote");
    if (result.unknown_card_ids?.length) {
      note.classList.add("warn");
      note.textContent = `⚠ カードID未登録: ${result.unknown_card_ids.join(", ")}（精度に影響します）`;
    } else {
      note.classList.remove("warn");
      note.textContent = "自分基準の生Value（勝率換算なし）。単独局面・条件未検証の参考値です。";
    }

    const handCnt = body.cards.filter((c) => c.owner === "self" && c.zone === "hand").length;
    const entry = `${new Date().toLocaleTimeString()} / T${body.turn} ${$("phase").selectedOptions[0].textContent} / 自手札${handCnt} 相手${body.opp_hand_count} / ${result.value >= 0 ? "+" : ""}${result.value.toFixed(3)} (${result.label})`;
    history.unshift(entry);
    history = history.slice(0, 100);
    $("historyCount").textContent = String(history.length);
    $("history").replaceChildren(...history.map((t) => node("li", t)));
  } catch (e) {
    if (rev !== revision) return;
    $("status").textContent = "評価エラー";
    $("value").textContent = "未評価";
    renderEvalGauge(null);
    showError(e.message);
  }
}

function zones(owner) {
  return Object.keys(zoneNames).filter((z) => owner === "self" || !["hand", "extra"].includes(z));
}

function nextSlot(owner, zone, except) {
  const max = zone === "mzone" ? 7 : 8;
  const order = zone === "mzone" ? [0, 1, 2, 3, 4, 5, 6] : [0, 1, 2, 3, 4, 5, 6, 7];
  return order.find(
    (i) => !cards.some((c) => c !== except && c.owner === owner && c.zone === zone && c.slot === i)
  );
}

function renderBoard() {
  renderVisualBoard();
}

function renderLiveCandidates(candidates) {
  const list = $("liveCandidates");
  list.replaceChildren();
  if (!candidates.length) {
    list.innerHTML = `<div class="empty-hint">この入力では候補を生成できません。</div>`;
    return;
  }
  candidates.slice(0, 3).forEach((c, idx) => {
    const pct = (c.prob * 100).toFixed(1);
    // 2026-12-03 review fix: simple candidates whose conditions were not checked lost their 「条件未検証」 note and
    // looked like real AI recommendations; the note stays visible and such a move is not called 最有力.
    const unverified = c.label.includes("（条件未検証）");
    const isTop = idx === 0 && c.prob > 0 && !unverified;
    const item = document.createElement("div");
    item.className = `cand-item ${isTop ? "top" : ""}`;
    const badge = (isTop ? `<span class="cand-badge">最有力</span>` : "")
      + (unverified ? `<span class="cand-badge unverified" title="発動条件や素材をチェックしていない簡易候補です（打てない手のこともあります）">条件未検証</span>` : "");
    const labelClean = c.label.replace("（条件未検証）", "");
    item.innerHTML = `
      <div class="cand-fill" style="width:${pct}%"></div>
      <div class="cand-content">
        <span>${badge}${escapeHtml(labelClean)}</span>
        <span class="cand-prob">${pct}%</span>
      </div>
    `;
    item.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const source = c.card_index !== null && c.card_index !== undefined ? cards[c.card_index] : null;
      if (source) {
        openLiveCardPopover({ liveSource: source });
      } else {
        $("selectionNote").textContent = `${labelClean}（全体行動）`;
      }
    });
    list.appendChild(item);
  });
}

function populateZoneSelect(owner) {
  const prev = $("zone").value;
  const allowed = zones(owner);
  $("zone").replaceChildren(
    ...allowed.map((z) => {
      const o = node("option", zoneNames[z]);
      o.value = z;
      return o;
    })
  );
  if (allowed.includes(prev)) {
    $("zone").value = prev;
  }
}

function syncInputAction() {
  const isOppAction = pickerMode === "opp_action";
  if (!isOppAction) {
    $("inputAction").value = "board";
  }
  const action = $("inputAction").value;
  $("inputActionWrap").classList.toggle("hidden", !isOppAction);
  $("zoneWrap").classList.toggle("hidden", isOppAction);

  const dest = { hand_grave: "grave", hand_summon: "mzone", hand_activate: "szone" }[action];
  if (dest && Array.from($("zone").options).some((o) => o.value === dest)) {
    $("zone").value = dest;
  }
}

function setPickerMode(mode, opts = {}) {
  pickerMode = mode;
  $("tabSelf").classList.toggle("active", mode === "self");
  $("tabOppAction").classList.toggle("opp-active", mode === "opp_action");
  $("tabOppBoard").classList.toggle("opp-active", mode === "opp_board");

  const owner = mode === "self" ? "self" : "opponent";
  $("owner").value = owner;
  populateZoneSelect(owner);

  if (mode === "opp_action") {
    if ($("inputAction").value === "board") {
      $("inputAction").value = "hand_grave";
    }
    $("pickerHint").className = "picker-hint opp-mode";
    $("pickerHint").textContent = "相手が手札から使用したカードを選択 → 相手の手札枚数を自動で−1します。";
  } else if (mode === "opp_board") {
    $("inputAction").value = "board";
    $("pickerHint").className = "picker-hint opp-mode";
    $("pickerHint").textContent = "枚数を変えずに相手の公開盤面・墓地・除外へ追加します。";
  } else {
    $("inputAction").value = "board";
    $("pickerHint").className = "picker-hint";
    $("pickerHint").textContent = "カードをクリックで追加。追加済みカードをクリックすると召喚・効果処理ができます。";
  }

  if (!opts.keepScope) {
    $("scope").value = owner === "opponent" ? "all" : "deck";
  }
  syncInputAction();
  if (!opts.skipSearch) {
    search();
  }
}

function add(c) {
  if (replaceTarget && cards.includes(replaceTarget)) {
    if (!c.code) return;
    pushUndo();
    replaceTarget.code = c.code;
    replaceTarget.name = c.name;
    replaceTarget.position = 1;
    replaceTarget = null;
    renderBoard();
    changed();
    setLastAction(`相手: 裏側カード → ${c.name} に確定`);
    return;
  }

  if ($("inputAction").value !== "board") {
    recordOpponentAction(c);
    return;
  }

  const owner = $("owner").value;
  const zone = $("zone").value;
  if (!c.code && owner !== "opponent") return;

  let slot;
  if (["mzone", "szone"].includes(zone)) {
    slot =
      liveTarget && liveTarget.owner === owner && liveTarget.zone === zone && liveTarget.slot !== undefined
        ? liveTarget.slot
        : nextSlot(owner, zone);
    if (slot === undefined) {
      showError("そのゾーンに空きがありません。");
      return;
    }
    if (cards.some((x) => x.owner === owner && x.zone === zone && x.slot === slot)) {
      showError("その位置は使用中です。");
      return;
    }
  }

  pushUndo();
  const newCard = {
    owner,
    zone,
    code: c.code,
    name: c.name,
    position: c.code ? (owner === "self" && zone === "extra" ? 8 : 1) : 8,
    ...(slot === undefined ? {} : { slot }),
  };
  cards.push(newCard);
  liveTarget = null;
  selectedLiveCard = null;
  pendingPlacement = null;
  renderBoard();
  changed();
  setLastAction(`${owner === "self" ? "自分" : "相手"}: ${c.name || "裏側カード"} → ${zoneNames[zone]}へ追加`);
}

function recordOpponentAction(c) {
  try {
    const prev = actionBackup();
    const result = LiveActions.applyPublicAction(
      cards,
      { opp_hand_count: Number($("opp_hand_count").value) },
      { ...c, owner: "opponent" },
      $("inputAction").value
    );
    undoStack.push(prev);
    if (undoStack.length > 30) undoStack.shift();
    $("undoAction").disabled = false;

    cards = result.cards;
    $("opp_hand_count").value = result.counts.opp_hand_count;
    liveTarget = null;
    selectedLiveCard = null;
    pendingPlacement = null;
    renderBoard();
    changed();
    setLastAction(`相手: ${c.name} / ${$("inputAction").selectedOptions[0].textContent}（手札−1）`);
  } catch (e) {
    showError(e.message);
  }
}

/* ==================== Effect Resolution Modal ==================== */
let activeEffectSession = null;

function closeEffectModal(applyAutoGrave = false) {
  if (applyAutoGrave && activeEffectSession) {
    const { sourceCard, autoGrave } = activeEffectSession;
    const chk = $("effectAutoGraveChk");
    if (autoGrave && chk && chk.checked && cards.includes(sourceCard) && sourceCard.zone !== "grave") {
      pushUndo();
      sourceCard.zone = "grave";
      delete sourceCard.slot;
      sourceCard.position = 1;
      renderBoard();
      changed();
    }
  }
  activeEffectSession = null;
  $("effectModal").classList.add("hidden");
}

function applyEffectTargetResolution(cand, dest) {
  const sourceZone = cand.source_zone || "deck";
  pushUndo();
  liveCardMeta.set(cand.code, { ...liveCardMeta.get(cand.code), ...cand });

  // Remove existing copy from grave/extra/hand/removed if pulling from non-deck zone
  let existing = null;
  if (sourceZone !== "deck") {
    existing = cards.find((x) => x.owner === "self" && x.zone === sourceZone && x.code === cand.code);
  }

  let targetZone = dest;
  let position = 1;
  if (dest === "szone_facedown") {
    targetZone = "szone";
    position = 8;
  }

  let slot;
  if (targetZone === "mzone") {
    slot = nextSlot("self", "mzone", existing);
    if (slot === undefined) {
      undoStack.pop();
      showError("モンスターゾーンに空きがありません。");
      return false;
    }
  } else if (targetZone === "szone") {
    const isField = cand.type_label === "フィールド魔法" && position === 1;
    if (isField && !cards.some((x) => x !== existing && x.owner === "self" && x.zone === "szone" && x.slot === 5)) {
      slot = 5;
    } else {
      slot = Array.from({ length: 5 }, (_, i) => i).find(
        (i) => !cards.some((x) => x !== existing && x.owner === "self" && x.zone === "szone" && x.slot === i)
      );
      if (slot === undefined) {
        undoStack.pop();
        showError("魔法・罠ゾーンに空きがありません。");
        return false;
      }
    }
  }

  if (existing) {
    existing.zone = targetZone;
    existing.position = position;
    if (slot !== undefined) existing.slot = slot;
    else delete existing.slot;
  } else {
    cards.push({
      owner: "self",
      zone: targetZone,
      code: cand.code,
      name: cand.name,
      position,
      ...(slot === undefined ? {} : { slot }),
    });
  }

  // Adjust remaining deck count when searching/summoning from deck
  if (sourceZone === "deck") {
    const dc = Number($("own_deck_count").value) || 0;
    if (dc > 0) $("own_deck_count").value = String(dc - 1);
  }

  renderBoard();
  changed();
  const destLbl = dest === "szone_facedown" ? "魔法・罠(裏側)" : zoneNames[targetZone];
  setLastAction(`効果処理: ${cand.name} → ${destLbl}`);
  return true;
}

const DEST_BTN_LABEL = {
  hand: "✋ 手札へ",
  mzone: "⚡ 特殊召喚",
  grave: "🪦 墓地へ",
  szone: "✨ 場に置く",
  szone_facedown: "🂠 セット",
};

const SRC_LABEL = {
  deck: "デッキ",
  extra: "EX",
  grave: "墓地",
  hand: "手札",
  removed: "除外",
};

function renderEffectCandidateCard(cand, dests, onPick) {
  const cardEl = node("div", undefined, "effect-cand-card");
  cardEl.append(cardThumb(cand));
  cardEl.append(node("div", cand.name, "effect-cand-name"));
  const metaParts = [SRC_LABEL[cand.source_zone] || cand.source_zone];
  if (cand.remaining > 1) metaParts.push(`残${cand.remaining}`);
  if (cand.frame !== "spell" && cand.frame !== "trap" && cand.atk !== undefined) {
    metaParts.push(`${cand.atk < 0 ? "?" : cand.atk}/${cand.def < 0 ? "?" : cand.def}`);
  }
  cardEl.append(node("div", metaParts.join(" · "), "effect-cand-meta"));

  const btnRow = node("div", undefined, "effect-cand-btns");
  if (dests.length === 1) {
    const btn = node("button", DEST_BTN_LABEL[dests[0]] || "選択", "btn btn-primary");
    btn.type = "button";
    btn.onclick = (ev) => {
      ev.stopPropagation();
      onPick(cand, dests[0]);
    };
    btnRow.appendChild(btn);
    cardEl.style.cursor = "pointer";
    cardEl.onclick = () => onPick(cand, dests[0]);
  } else {
    for (const d of dests) {
      const btn = node("button", DEST_BTN_LABEL[d] || d, d === "mzone" ? "btn btn-accent" : "btn btn-primary");
      btn.type = "button";
      btn.onclick = (ev) => {
        ev.stopPropagation();
        onPick(cand, d);
      };
      btnRow.appendChild(btn);
    }
  }
  cardEl.appendChild(btnRow);
  return cardEl;
}

function renderEffectModalBody(dataRes) {
  const body = $("effectModalBody");
  body.replaceChildren();
  const options = dataRes.options || [];
  const totalSteps = options.reduce((acc, o) => acc + (o.steps?.length || 0), 0);

  if (!options.length) {
    body.appendChild(
      node(
        "div",
        "このカードに自動抽出されたサーチ・特殊召喚対象はありません。下の「デッキ・EXから手動で選ぶ」または「処理を完了する」をご利用ください。",
        "empty-hint"
      )
    );
  }

  for (const opt of options) {
    for (const [sIdx, st] of (opt.steps || []).entries()) {
      const stepCard = node("div", undefined, "effect-step-card");
      const head = node("div", undefined, "effect-step-head");
      const titleTxt = opt.steps.length > 1 ? `${opt.clause_id} (${sIdx + 1}/${opt.steps.length}): ${st.description}` : `${opt.clause_id}: ${st.description}`;
      head.appendChild(node("span", titleTxt));
      const badge = node("span", st.candidates.length ? `候補 ${st.candidates.length}件` : "該当なし", "effect-step-badge");
      head.appendChild(badge);
      stepCard.appendChild(head);

      if (st.candidates.length) {
        const grid = node("div", undefined, "effect-cand-grid");
        for (const cand of st.candidates) {
          grid.appendChild(
            renderEffectCandidateCard(cand, st.destinations, (picked, dest) => {
              if (!applyEffectTargetResolution(picked, dest)) return;
              stepCard.classList.add("resolved");
              badge.classList.add("done");
              badge.textContent = `✓ ${picked.name} → ${dest === "szone_facedown" ? "セット" : zoneNames[dest]}`;
              // If single-option single-step effect, auto-complete and close for 1-click flow!
              if (options.length === 1 && totalSteps === 1) {
                closeEffectModal(true);
              }
            })
          );
        }
        stepCard.appendChild(grid);
      } else {
        stepCard.appendChild(node("div", "現在のデッキ残り・墓地・EXに該当する候補がありません。", "empty-hint"));
      }
      body.appendChild(stepCard);
    }
  }

  // Manual fallback drawer (collapsed unless no options OR toggled)
  const manualWrap = node("div", undefined, "effect-step-card hidden");
  manualWrap.id = "effectManualDrawer";
  const filterInput = node("input", undefined, "effect-manual-filter");
  filterInput.placeholder = "デッキ・EX・墓地のカード名で絞り込み…";
  const manualGrid = node("div", undefined, "effect-cand-grid");

  function drawManual(q) {
    manualGrid.replaceChildren();
    const normQ = (q || "").trim().toLowerCase();
    const items = (dataRes.fallback_cards || []).filter((c) => !normQ || c.name.toLowerCase().includes(normQ)).slice(0, 24);
    for (const cand of items) {
      manualGrid.appendChild(
        renderEffectCandidateCard(cand, ["hand", "mzone", "grave"], (picked, dest) => {
          if (applyEffectTargetResolution(picked, dest)) {
            closeEffectModal(true);
          }
        })
      );
    }
  }

  filterInput.oninput = () => drawManual(filterInput.value);
  drawManual("");
  manualWrap.append(node("div", "デッキ残り・EX・墓地から手動選択", "effect-step-head"), filterInput, manualGrid);
  body.appendChild(manualWrap);

  $("effectShowAllBtn").onclick = () => {
    manualWrap.classList.toggle("hidden");
    if (!manualWrap.classList.contains("hidden")) filterInput.focus();
  };
}

async function openEffectModal(sourceCard, opts = {}) {
  try {
    const res = await api("/api/live/effect_suggestions", {
      code: sourceCard.code,
      deck_id: $("deck").value,
      cards: cards.map((c) => ({ owner: c.owner, zone: c.zone, code: c.code, position: c.position, slot: c.slot })),
      source_zone: sourceCard.zone,
    });

    if (opts.onSummonOnly) {
      const summonOpt = (res.options || []).find(
        (o) =>
          /召喚|特殊召喚/.test(o.full_text) &&
          (o.steps || []).some((s) => s.kind !== "self_summon" && (s.candidates || []).length > 0)
      );
      if (!summonOpt) return;
      res.options = [summonOpt];
    }

    // If activated spell/trap has no target steps (e.g., Upstart / Imperm / Cyclone), auto-send to grave with toast!
    if (opts.activatedFromHand && (!res.options || !res.options.length)) {
      if (res.auto_grave_after && cards.includes(sourceCard)) {
        sourceCard.zone = "grave";
        delete sourceCard.slot;
        sourceCard.position = 1;
        renderBoard();
        changed();
        setLastAction(`発動処理: ${sourceCard.name} → 墓地`);
      } else {
        setLastAction(`発動: ${sourceCard.name}`);
      }
      return;
    }

    activeEffectSession = {
      sourceCard,
      autoGrave: Boolean(res.auto_grave_after && sourceCard.zone !== "grave"),
    };
    $("effectModalTitle").textContent = `⚡ ${sourceCard.name} の効果処理`;
    $("effectModalSubtitle").textContent = opts.onSummonOnly
      ? "召喚・特殊召喚時の効果候補が見つかりました。使用しない場合は閉じてください。"
      : "対象のカードをクリックすると、そのまま手札・場・墓地へ処理します。";

    const agWrap = $("effectAutoGraveWrap");
    if (activeEffectSession.autoGrave) {
      agWrap.classList.remove("hidden");
      $("effectAutoGraveChk").checked = true;
    } else {
      agWrap.classList.add("hidden");
    }

    $("effectFinishBtn").textContent = opts.onSummonOnly ? "使わない / 閉じる" : "処理を完了する";
    renderEffectModalBody(res);
    $("effectModal").classList.remove("hidden");
  } catch (e) {
    showError(e.message);
  }
}

async function maybePromptOnSummonEffect(c) {
  await openEffectModal(c, { onSummonOnly: true });
}

/* ==================== Navigation & Init ==================== */
function nextTurn(own) {
  if (($("own_turn").value === "true") === own) {
    setPickerMode(own ? "self" : "opp_board");
    return;
  }
  pushUndo();
  $("turn").value = String(Number($("turn").value) + 1);
  $("own_turn").value = String(own);
  $("phase").value = "draw";
  setPickerMode(own ? "self" : "opp_board");
  changed();
  setLastAction(`${own ? "自分" : "相手"}ターンへ切替`);
}

function undoAction() {
  if (!undoStack.length) return;
  const prev = undoStack.pop();
  cards = prev.cards;
  for (const f of fields) {
    $(f).value = prev.fields[f];
  }
  selectedLiveCard = null;
  pendingPlacement = null;
  liveTarget = null;
  replaceTarget = null;
  closePopover();
  $("undoAction").disabled = undoStack.length === 0;
  setPickerMode($("own_turn").value === "true" ? "self" : "opp_board", { skipSearch: true });
  renderBoard();
  changed();
  setLastAction("直前の操作を取り消しました");
}

async function search() {
  const ver = ++searchVersion;
  const choicesEl = $("choices");
  choicesEl.innerHTML = `<div class="empty-hint">検索中…</div>`;
  try {
    const params = new URLSearchParams({ q: $("search").value });
    if ($("scope").value === "deck") params.set("deck", $("deck").value);
    const d = await api("/api/live/cards?" + params);
    if (ver !== searchVersion) return;
    choicesEl.replaceChildren();
    if (!d.cards.length) {
      choicesEl.innerHTML = `<div class="empty-hint">該当するカードがありません。検索範囲を「全カード」にしてお試しください。</div>`;
      return;
    }
    for (const c of d.cards) {
      liveCardMeta.set(c.code, c);
      const btn = node("button", undefined, "choice-card");
      btn.type = "button";
      btn.title = c.name;
      btn.append(cardThumb(c), node("span", c.name, "choice-name"));
      if (c.count && c.count > 1) {
        btn.append(node("span", `×${c.count}`, "choice-count"));
      }
      btn.addEventListener("click", () => add(c));
      choicesEl.appendChild(btn);
    }
  } catch (e) {
    if (ver === searchVersion) showError(e.message);
  }
}

async function hydrateMissingMeta() {
  const missing = [...new Set(cards.map((c) => c.code).filter((code) => code > 0 && !liveCardMeta.has(code)))];
  if (!missing.length) return;
  try {
    const d = await api("/api/live/cards?codes=" + missing.join(","));
    for (const c of d.cards || []) {
      liveCardMeta.set(c.code, c);
    }
    renderVisualBoard();
  } catch {}
}

function models(preferred) {
  const d = catalog.find((x) => x.id === $("deck").value);
  if (!d) return;
  $("model").replaceChildren(
    ...d.models
      .filter((m) => m.available)
      .map((m) => {
        const o = node("option", m.label);
        o.value = m.id;
        return o;
      })
  );
  if (preferred && [...$("model").options].some((o) => o.value === preferred)) {
    $("model").value = preferred;
  }
}

function setSidebarTab(tab) {
  const tabs = [
    ["input", "sidebarTabInput", "panelInput"],
    ["settings", "sidebarTabSettings", "panelSettings"],
    ["history", "sidebarTabHistory", "panelHistory"],
  ];
  for (const [key, btnId, panelId] of tabs) {
    $(btnId).classList.toggle("active", key === tab);
    $(panelId).classList.toggle("hidden", key !== tab);
  }
}

async function init() {
  try {
    catalog = (await api("/api/catalog")).decks.filter((d) => d.available);
    for (const d of catalog) {
      const o = node("option", d.name);
      o.value = d.id;
      $("deck").appendChild(o);
    }
    models();

    let saved = null;
    try {
      saved = JSON.parse(localStorage.getItem(storageKey));
    } catch {}
    if (saved && catalog.some((d) => d.id === saved.deck) && Array.isArray(saved.data?.cards)) {
      $("deck").value = saved.deck;
      models(saved.data.model_id);
      for (const f of fields) {
        if (saved.data[f] !== undefined) $(f).value = String(saved.data[f]);
      }
      cards = saved.data.cards.map((c, i) => ({
        ...c,
        name: saved.names?.[i] || (c.code ? String(c.code) : "裏側・不明"),
      }));
    }

    initVisualBoard();
    setSidebarTab("input");
    setPickerMode($("own_turn").value === "true" ? "self" : "opp_board");
    updateTopStatus();
    renderBoard();
    hydrateMissingMeta();

    $("btnCloseError").onclick = () => showError("");

    $("sidebarTabInput").onclick = () => setSidebarTab("input");
    $("sidebarTabSettings").onclick = () => setSidebarTab("settings");
    $("sidebarTabHistory").onclick = () => setSidebarTab("history");

    $("tabSelf").onclick = () => {
      liveTarget = null;
      replaceTarget = null;
      setPickerMode("self");
      renderVisualBoard();
    };
    $("tabOppAction").onclick = () => {
      liveTarget = null;
      replaceTarget = null;
      setPickerMode("opp_action");
      renderVisualBoard();
      $("search").focus();
    };
    $("tabOppBoard").onclick = () => {
      liveTarget = null;
      setPickerMode("opp_board");
      renderVisualBoard();
    };

    $("btnQuickHandtrap").onclick = () => {
      setSidebarTab("input");
      setPickerMode("opp_action");
      $("inputAction").value = "hand_grave";
      syncInputAction();
      $("search").focus();
    };

    $("phase").onchange = changed;

    $("settings").onchange = (e) => {
      if (e.target.id === "own_turn") {
        setPickerMode($("own_turn").value === "true" ? "self" : "opp_board", { skipSearch: true });
      }
      changed();
    };

    for (const btn of document.querySelectorAll("[data-step-target]")) {
      btn.addEventListener("click", () => {
        const target = $(btn.dataset.stepTarget);
        const delta = Number(btn.dataset.step);
        const min = Number(target.min ?? 0);
        const max = Number(target.max ?? 99);
        const next = Math.max(min, Math.min(max, (Number(target.value) || 0) + delta));
        if (next === Number(target.value)) return;
        pushUndo();
        target.value = String(next);
        changed();
      });
    }

    $("inputAction").onchange = syncInputAction;
    $("zone").onchange = () => {
      if (liveTarget) liveTarget = null;
      renderVisualBoard();
    };
    $("opponentTurn").onclick = () => nextTurn(false);
    $("selfTurn").onclick = () => nextTurn(true);
    $("undoAction").onclick = undoAction;
    $("model").onchange = changed;
    $("deck").onchange = () => {
      models();
      search();
      changed();
      setLastAction(`デッキ変更: ${$("deck").selectedOptions[0]?.textContent || $("deck").value}`);
    };
    $("scope").onchange = search;
    $("search").oninput = () => {
      $("clearSearchBtn").classList.toggle("hidden", !$("search").value);
      searchVersion++;
      $("choices").innerHTML = `<div class="empty-hint">検索中…</div>`;
      clearTimeout(searchTimer);
      searchTimer = setTimeout(search, 160);
    };
    $("clearSearchBtn").onclick = () => {
      $("search").value = "";
      $("clearSearchBtn").classList.add("hidden");
      search();
      $("search").focus();
    };

    $("unknown").onclick = () => {
      if (pickerMode === "self") setPickerMode("opp_board", { skipSearch: true });
      if (!["mzone", "szone", "removed"].includes($("zone").value)) {
        $("zone").value = "szone";
      }
      $("inputAction").value = "board";
      syncInputAction();
      add({ code: 0, name: "裏側・不明" });
    };

    $("analyze").onclick = analyze;
    $("auto").onchange = () => {
      clearTimeout(timer);
      if ($("auto").checked) changed();
    };

    $("reset").onclick = () => {
      if (confirm("手札・盤面・評価の記録をリセットしますか？")) {
        localStorage.removeItem(storageKey);
        location.reload();
      }
    };

    $("loadExtra").onclick = async () => {
      try {
        const d = await api("/api/live/cards?deck=" + encodeURIComponent($("deck").value));
        pushUndo();
        cards = cards.filter((c) => c.owner !== "self" || c.zone !== "extra");
        for (const c of d.cards.filter((x) => x.extra)) {
          liveCardMeta.set(c.code, c);
          for (let i = 0; i < c.count; i++) {
            cards.push({ owner: "self", zone: "extra", code: c.code, name: c.name, position: 8 });
          }
        }
        renderBoard();
        changed();
        setLastAction("自分のEXデッキを一括配置しました");
      } catch (e) {
        showError(e.message);
      }
    };

    $("effectModalClose").onclick = () => closeEffectModal(false);
    $("effectModalCloseBg").onclick = () => closeEffectModal(false);
    $("effectFinishBtn").onclick = () => closeEffectModal(true);
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && !$("effectModal").classList.contains("hidden")) {
        closeEffectModal(false);
      }
    });
  } catch (e) {
    showError(e.message);
  }
}

init();
