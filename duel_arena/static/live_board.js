/* Interactive visual board, card action popover, & Duel Simulator-inspired layout for /live. */
const el = (id) => document.getElementById(id);

let currentState = null;
let busy = false;
let selectedLiveCard = null;
let pendingPlacement = null; // { card, targetZone, position, modeLabel, allowEmz, checkOnSummon }
let liveTarget = null;
let replaceTarget = null;

function liveOwner(seat) {
  return seat === currentState.viewer ? "self" : "opponent";
}

function slotLabel(zone, idx) {
  if (zone === "mzone") {
    return idx >= 5 ? `EX-${idx - 4}` : `M${idx + 1}`;
  }
  if (zone === "szone") {
    if (idx === 5) return "FIELD";
    if (idx >= 6) return `P${idx - 5}`;
    return `S${idx + 1}`;
  }
  return String(idx + 1);
}

function cardZoneSummary(c) {
  const who = c.owner === "self" ? "自分" : "相手";
  const zName = zoneNames[c.zone] || c.zone;
  if (["mzone", "szone"].includes(c.zone) && c.slot !== undefined) {
    return `${who} ${zName} (${slotLabel(c.zone, c.slot)})`;
  }
  return `${who} ${zName}`;
}

function toInspectorCard(c) {
  const meta = liveCardMeta.get(c.code) || {};
  return {
    ...meta,
    ...c,
    visible: Boolean(c.code),
    frame: meta.frame || "effect",
    defense_pos: c.zone === "mzone" && (c.position === 4 || c.position === 8),
    face_down: c.position === 8,
    location: LIVE_LOC[c.zone] || 0,
  };
}

// 2026-12-03 review fix: face-down defence monsters were drawn upright, and without a location the board's
// 「セット／裏守備」 labels never showed on /live.
const LIVE_LOC = { hand: 0x02, mzone: 0x04, szone: 0x08, grave: 0x10, removed: 0x20, extra: 0x40 };

function chooseLiveCard(c) {
  selectedLiveCard = c;
  pendingPlacement = null;
  liveTarget = null;
  replaceTarget = null;
  renderVisualBoard();
}

function moveCardToZone(c, owner, zone, slot, opts = {}) {
  if (!c) return false;
  if (owner !== c.owner) {
    showError("持ち主側の移動先を選んでください。");
    return false;
  }
  if (owner === "opponent" && ["hand", "extra"].includes(zone)) {
    showError("相手の非公開領域へ戻す場合はカードを削除し、手札・EX枚数を調整してください。");
    return false;
  }
  if (!c.code && zone === "grave") {
    showError("公開されたカード名を検索して記録し、元の裏側カードを削除してください。");
    return false;
  }
  let resolvedSlot = slot;
  if (["mzone", "szone"].includes(zone)) {
    if (resolvedSlot === undefined || resolvedSlot === null) {
      resolvedSlot = nextSlot(owner, zone, c);
      if (resolvedSlot === undefined) {
        showError("そのゾーンに空きがありません。");
        return false;
      }
    } else if (cards.some((x) => x !== c && x.owner === owner && x.zone === zone && x.slot === resolvedSlot)) {
      showError("移動先には別のカードがあります。");
      return false;
    }
  }
  if (!opts.skipUndo) pushUndo();
  const prevZone = c.zone;
  c.zone = zone;
  if (["mzone", "szone"].includes(zone)) {
    c.slot = resolvedSlot;
  } else {
    delete c.slot;
    delete c.atk;
    delete c.def;
    delete c.disabled;
  }
  if (opts.position !== undefined) {
    c.position = opts.position;
  } else if (zone === "grave" || zone === "hand") {
    c.position = c.code ? 1 : 8;
  } else if (zone === "extra" && c.owner === "self") {
    c.position = 8;
  } else if (prevZone === "extra" || prevZone === "hand") {
    c.position = c.code ? 1 : 8;
  }

  selectedLiveCard = null;
  pendingPlacement = null;
  liveTarget = null;
  replaceTarget = null;
  closePopover();
  renderBoard();
  changed();
  setLastAction(`${c.owner === "self" ? "自分" : "相手"}: ${c.name || "裏側カード"} → ${zoneNames[zone]}`);
  if (opts.checkOnSummon && zone === "mzone" && c.code && c.position !== 8) {
    maybePromptOnSummonEffect(c);
  }
  return true;
}

function targetLiveZone(owner, zone, slot) {
  if (pendingPlacement && cards.includes(pendingPlacement.card)) {
    const p = pendingPlacement;
    if (owner !== p.card.owner || zone !== p.targetZone) {
      showError(`${zoneNames[p.targetZone]}の空き枠をクリックしてください。`);
      return;
    }
    moveCardToZone(p.card, owner, zone, slot, {
      position: p.position,
      checkOnSummon: p.checkOnSummon,
    });
    return;
  }
  if (selectedLiveCard && cards.includes(selectedLiveCard)) {
    moveCardToZone(selectedLiveCard, owner, zone, slot);
    return;
  }
  replaceTarget = null;
  liveTarget = slot !== undefined ? { owner, zone, slot } : { owner, zone };
  if (typeof setSidebarTab === "function") setSidebarTab("input");
  setPickerMode(owner === "self" ? "self" : "opp_board", { keepSearch: true });
  if ($("zone") && Array.from($("zone").options).some((o) => o.value === zone)) {
    $("zone").value = zone;
  }
  renderVisualBoard();
  $("search").focus();
}

function findTileElementForCard(card) {
  const src = card.liveSource || card;
  for (const tile of document.querySelectorAll(".card-tile")) {
    if (tile.arenaCard === card || (tile.arenaCard && tile.arenaCard.liveSource === src)) {
      return tile;
    }
  }
  return null;
}

function startPlacementPrompt(card, targetZone, position, modeLabel, opts = {}) {
  closePopover();
  selectedLiveCard = null;
  liveTarget = null;
  replaceTarget = null;

  // Check if any slot is free
  const maxSlot = targetZone === "mzone" ? (opts.allowEmz ? 7 : 5) : 5;
  const freeSlots = [];
  for (let i = 0; i < maxSlot; i++) {
    if (!cards.some((x) => x !== card && x.owner === card.owner && x.zone === targetZone && x.slot === i)) {
      freeSlots.push(i);
    }
  }
  if (!freeSlots.length) {
    showError(`${zoneNames[targetZone]}に空きがありません。`);
    return;
  }
  // If Field Spell or only 1 slot, place immediately for 1-click speed
  if (opts.preferFieldSlot) {
    const fieldOccupied = cards.some((x) => x !== card && x.owner === card.owner && x.zone === "szone" && x.slot === 5);
    if (!fieldOccupied) {
      moveCardToZone(card, card.owner, "szone", 5, { position, checkOnSummon: opts.checkOnSummon });
      return;
    }
  }
  pendingPlacement = {
    card,
    targetZone,
    position,
    modeLabel,
    allowEmz: Boolean(opts.allowEmz),
    checkOnSummon: Boolean(opts.checkOnSummon),
  };
  renderVisualBoard();
}

function addPopoverBtn(container, label, cls, onClick) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = `action-btn ${cls || ""}`;
  btn.textContent = label;
  btn.addEventListener("click", (ev) => {
    ev.stopPropagation();
    onClick();
  });
  container.appendChild(btn);
  return btn;
}

function openLiveCardPopover(card) {
  const c = card.liveSource;
  if (!c) return;
  const pop = el("cardPopover");
  const meta = liveCardMeta.get(c.code) || {};
  const isSpellTrap = meta.frame === "spell" || meta.frame === "trap";
  const isFieldSpell = meta.type_label === "フィールド魔法";

  pop.innerHTML = "";
  const title = node("div", c.code ? c.name : "裏側カード（不明）", "pop-title");
  pop.appendChild(title);

  const subParts = [cardZoneSummary(c)];
  if (c.code && !isSpellTrap && meta.atk !== undefined) {
    const a = c.atk ?? meta.atk;
    const d = c.def ?? meta.def;
    subParts.push(meta.frame === "link" ? `ATK ${a} / LINK-${meta.level}` : `ATK ${a < 0 ? "?" : a} / DEF ${d < 0 ? "?" : d}`);
  } else if (meta.type_label) {
    subParts.push(meta.type_label);
  }
  pop.appendChild(node("div", subParts.join(" · "), "pop-subtitle"));

  if (c.owner === "self") {
    if (c.zone === "hand") {
      if (isSpellTrap) {
        addPopoverBtn(pop, "⚡ 発動して効果を使う", "pop-effect", () => {
          closePopover();
          activateSpellTrapFromHand(c, isFieldSpell);
        });
        addPopoverBtn(pop, "🂠 魔法・罠ゾーンにセット", "", () => {
          startPlacementPrompt(c, "szone", 8, "裏側セット");
        });
      } else {
        addPopoverBtn(pop, "⚔ 通常召喚", "pop-summon", () => {
          startPlacementPrompt(c, "mzone", 1, "通常召喚", { checkOnSummon: true });
        });
        addPopoverBtn(pop, "⚡ 特殊召喚", "pop-summon", () => {
          startPlacementPrompt(c, "mzone", 1, "特殊召喚", { allowEmz: true, checkOnSummon: true });
        });
        addPopoverBtn(pop, "🛡 裏守備セット", "", () => {
          startPlacementPrompt(c, "mzone", 8, "裏守備セット");
        });
        addPopoverBtn(pop, "✨ 手札で効果を発動", "pop-effect", () => {
          closePopover();
          openEffectModal(c);
        });
      }
      const grid = node("div", undefined, "pop-section-grid");
      addPopoverBtn(grid, "🪦 墓地へ", "pop-compact", () => moveCardToZone(c, "self", "grave"));
      addPopoverBtn(grid, "🌀 除外へ", "pop-compact", () => moveCardToZone(c, "self", "removed"));
      pop.appendChild(grid);
      addPopoverBtn(pop, "🗑 削除（デッキ等へ戻す）", "pop-danger pop-compact", () => removeLiveCard(c));
    } else if (c.zone === "mzone" || c.zone === "szone") {
      if (c.code && !c.disabled) {
        addPopoverBtn(pop, "⚡ 効果を発動（サーチ/特殊召喚）", "pop-effect", () => {
          closePopover();
          openEffectModal(c);
        });
      }
      const grid = node("div", undefined, "pop-section-grid");
      if (c.zone === "mzone" && c.code) {
        addPopoverBtn(grid, c.position === 4 ? "⚔ 攻撃表示に" : "🛡 守備表示に", "pop-compact", () => {
          pushUndo();
          c.position = c.position === 4 ? 1 : 4;
          closePopover();
          renderBoard();
          changed();
        });
      }
      if (c.code) {
        addPopoverBtn(grid, c.position === 8 ? "👁 表側にする" : "🂠 裏側にする", "pop-compact", () => {
          pushUndo();
          c.position = c.position === 8 ? 1 : 8;
          closePopover();
          renderBoard();
          changed();
        });
        addPopoverBtn(grid, c.disabled ? "✅ 無効を解除" : "🚫 効果無効", "pop-compact", () => {
          pushUndo();
          c.disabled = !c.disabled;
          closePopover();
          renderBoard();
          changed();
        });
      }
      addPopoverBtn(grid, "↔ 別の枠へ移動", "pop-compact", () => {
        closePopover();
        chooseLiveCard(c);
      });
      if (c.zone === "mzone" && c.code) {
        addPopoverBtn(grid, "📊 ATK/DEF編集", "pop-compact", () => {
          closePopover();
          chooseLiveCard(c);
          setTimeout(() => $("selAtk")?.focus(), 20);
        });
      }
      addPopoverBtn(grid, "🪦 墓地へ送る", "pop-compact", () => moveCardToZone(c, "self", "grave"));
      addPopoverBtn(grid, "🌀 除外する", "pop-compact", () => moveCardToZone(c, "self", "removed"));
      addPopoverBtn(grid, "✋ 手札へ戻す", "pop-compact", () => moveCardToZone(c, "self", "hand"));
      pop.appendChild(grid);
      addPopoverBtn(pop, "🗑 削除", "pop-danger pop-compact", () => removeLiveCard(c));
    } else if (c.zone === "extra") {
      addPopoverBtn(pop, "⚡ EXから特殊召喚", "pop-summon", () => {
        startPlacementPrompt(c, "mzone", 1, "EX特殊召喚", { allowEmz: true, checkOnSummon: true });
      });
      const grid = node("div", undefined, "pop-section-grid");
      addPopoverBtn(grid, "🪦 墓地へ送る", "pop-compact", () => moveCardToZone(c, "self", "grave"));
      addPopoverBtn(grid, "🌀 除外する", "pop-compact", () => moveCardToZone(c, "self", "removed"));
      pop.appendChild(grid);
      addPopoverBtn(pop, "🗑 EXから削除", "pop-danger pop-compact", () => removeLiveCard(c));
    } else {
      // grave / removed
      if (c.code) {
        addPopoverBtn(pop, "⚡ 効果を発動", "pop-effect", () => {
          closePopover();
          openEffectModal(c);
        });
      }
      addPopoverBtn(pop, "⚡ フィールドへ特殊召喚", "pop-summon", () => {
        startPlacementPrompt(c, "mzone", 1, "特殊召喚", { allowEmz: true, checkOnSummon: true });
      });
      const grid = node("div", undefined, "pop-section-grid");
      addPopoverBtn(grid, "✋ 手札に加える", "pop-compact", () => moveCardToZone(c, "self", "hand"));
      addPopoverBtn(
        grid,
        c.zone === "grave" ? "🌀 除外する" : "🪦 墓地へ戻す",
        "pop-compact",
        () => moveCardToZone(c, "self", c.zone === "grave" ? "removed" : "grave")
      );
      pop.appendChild(grid);
      addPopoverBtn(pop, "🗑 削除", "pop-danger pop-compact", () => removeLiveCard(c));
    }
  } else {
    // Opponent card
    if (!c.code) {
      addPopoverBtn(pop, "🔍 公開カード名に確定", "pop-effect", () => {
        closePopover();
        replaceTarget = c;
        selectedLiveCard = null;
        pendingPlacement = null;
        if (typeof setSidebarTab === "function") setSidebarTab("input");
        setPickerMode("opp_board", { keepSearch: true });
        renderVisualBoard();
        $("search").focus();
      });
    }
    const grid = node("div", undefined, "pop-section-grid");
    if (c.zone === "mzone" && c.code) {
      addPopoverBtn(grid, c.position === 4 ? "⚔ 攻撃表示に" : "🛡 守備表示に", "pop-compact", () => {
        pushUndo();
        c.position = c.position === 4 ? 1 : 4;
        closePopover();
        renderBoard();
        changed();
      });
    }
    if (["mzone", "szone"].includes(c.zone) && c.code) {
      addPopoverBtn(grid, c.disabled ? "✅ 無効解除" : "🚫 効果無効", "pop-compact", () => {
        pushUndo();
        c.disabled = !c.disabled;
        closePopover();
        renderBoard();
        changed();
      });
    }
    addPopoverBtn(grid, "↔ 別の枠へ移動", "pop-compact", () => {
      closePopover();
      chooseLiveCard(c);
    });
    if (c.code) {
      addPopoverBtn(grid, "🪦 墓地へ送る", "pop-compact", () => moveCardToZone(c, "opponent", "grave"));
    }
    addPopoverBtn(grid, "🌀 除外する", "pop-compact", () => moveCardToZone(c, "opponent", "removed"));
    pop.appendChild(grid);
    addPopoverBtn(pop, "🗑 削除", "pop-danger pop-compact", () => removeLiveCard(c));
  }

  const anchor = findTileElementForCard(card);
  pop.classList.remove("hidden");
  const rect = anchor ? anchor.getBoundingClientRect() : { top: 140, right: 320, left: 100 };
  const top = Math.min(window.innerHeight - pop.offsetHeight - 12, Math.max(54, rect.top));
  let left = rect.right + 8;
  if (left + pop.offsetWidth + 12 > window.innerWidth) {
    left = Math.max(12, rect.left - pop.offsetWidth - 8);
  }
  pop.style.top = `${top}px`;
  pop.style.left = `${left}px`;
}

function removeLiveCard(c) {
  const removedName = c.name || "裏側カード";
  pushUndo();
  cards = cards.filter((x) => x !== c);
  if (selectedLiveCard === c) selectedLiveCard = null;
  if (pendingPlacement?.card === c) pendingPlacement = null;
  closePopover();
  renderBoard();
  changed();
  setLastAction(`削除: ${removedName}`);
}

function activateSpellTrapFromHand(c, isFieldSpell) {
  const slot = isFieldSpell ? 5 : nextSlot("self", "szone");
  if (slot === undefined) {
    showError("魔法・罠ゾーンに空きがありません。");
    return;
  }
  const alreadyOccupied = isFieldSpell && cards.some((x) => x !== c && x.owner === "self" && x.zone === "szone" && x.slot === 5);
  pushUndo();
  if (alreadyOccupied) {
    // Move previous field spell to grave
    const prevField = cards.find((x) => x !== c && x.owner === "self" && x.zone === "szone" && x.slot === 5);
    if (prevField) {
      prevField.zone = "grave";
      delete prevField.slot;
    }
  }
  c.zone = "szone";
  c.slot = slot;
  c.position = 1;
  renderBoard();
  changed();
  openEffectModal(c, { activatedFromHand: true });
}

function onArenaCardClick(card) {
  if (card.liveSource) {
    el("pileModal").classList.add("hidden");
    openLiveCardPopover(card);
    return;
  }
  if (card.controller !== currentState.viewer) {
    closePopover();
    selectedLiveCard = null;
    pendingPlacement = null;
    liveTarget = null;
    replaceTarget = null;
    if (typeof setSidebarTab === "function") setSidebarTab("input");
    setPickerMode("opp_action", { keepSearch: true });
    $("inputAction").value = "hand_grave";
    syncInputAction();
    renderVisualBoard();
    $("search").focus();
    setLastAction("相手の手札誘発・公開行動の入力に切り替えました");
  }
}

function onArenaZoneClick(seat, zone, slot) {
  closePopover();
  targetLiveZone(liveOwner(seat), zone, slot);
}

function onArenaPileClick(seat, zone) {
  if (selectedLiveCard || pendingPlacement) {
    targetLiveZone(liveOwner(seat), zone);
    return true;
  }
  return false;
}

function createPileBox(id, title, countId, stripId, owner, zone, extraClass) {
  const box = node("div", undefined, `pile-zone-box ${extraClass}`);
  box.id = id;
  box.dataset.owner = owner;
  box.dataset.zone = zone;
  box.innerHTML = `
    <div class="pile-zone-header">
      <span>${escapeHtml(title)} (<strong id="${countId}">0</strong>)</span>
    </div>
    <div class="pile-zone-cards" id="${stripId}"></div>
  `;
  box.addEventListener("click", () => {
    closePopover();
    targetLiveZone(owner, zone);
  });
  return box;
}

function mountLiveBoardStructure(host) {
  mountDuelBoard(host);

  const topHand = el("topHand");
  const oppHandWrap = node("div", undefined, "live-opp-hand-wrap");
  const oppLabel = node("div", undefined, "live-opp-hand-label");
  oppLabel.innerHTML = `<span>相手の手札 <strong id="oppHandTitleCount">5</strong>枚</span><small>クリックで誘発入力</small>`;
  oppHandWrap.appendChild(oppLabel);
  topHand.parentNode.insertBefore(oppHandWrap, topHand);
  oppHandWrap.appendChild(topHand);
  oppHandWrap.addEventListener("click", () => {
    closePopover();
    if (typeof setSidebarTab === "function") setSidebarTab("input");
    setPickerMode("opp_action", { keepSearch: true });
    $("inputAction").value = "hand_grave";
    syncInputAction();
    $("search").focus();
  });

  const duelGrid = el("duelGrid");
  duelGrid.append(
    createPileBox("oppGraveBox", "相手 墓地", "oppGraveCount", "oppGraveStrip", "opponent", "grave", "pile-zone-grave"),
    createPileBox("oppRemovedBox", "相手 除外", "oppRemovedCount", "oppRemovedStrip", "opponent", "removed", "pile-zone-removed"),
    createPileBox("selfGraveBox", "自分 墓地", "selfGraveCount", "selfGraveStrip", "self", "grave", "pile-zone-grave"),
    createPileBox("selfRemovedBox", "自分 除外", "selfRemovedCount", "selfRemovedStrip", "self", "removed", "pile-zone-removed")
  );

  const bottomHand = el("bottomHand");
  const decksRow = node("div", undefined, "bottom-decks-row");

  const handBox = node("div", undefined, "deck-box bottom-hand-box");
  handBox.id = "selfHandBox";
  handBox.innerHTML = `<div class="deck-box-header"><span>自分の手札 (<strong id="selfHandCount">0</strong>)</span><span class="muted-small">クリックで手札に追加</span></div>`;
  handBox.addEventListener("click", (ev) => {
    if (ev.target === handBox || ev.target.closest(".deck-box-header") || ev.target === bottomHand) {
      closePopover();
      targetLiveZone("self", "hand");
    }
  });

  const extraBox = node("div", undefined, "deck-box bottom-extra-box");
  extraBox.id = "selfExtraBox";
  extraBox.innerHTML = `
    <div class="deck-box-header"><span>EXデッキ (<strong id="selfExtraCount">0</strong>)</span><span class="muted-small">カードをクリックで特殊召喚</span></div>
    <div class="hand-row" id="selfExtraStrip"></div>
  `;
  extraBox.addEventListener("click", (ev) => {
    if (ev.target === extraBox || ev.target.closest(".deck-box-header")) {
      closePopover();
      targetLiveZone("self", "extra");
    }
  });

  bottomHand.parentNode.insertBefore(decksRow, bottomHand);
  handBox.appendChild(bottomHand);
  decksRow.append(handBox, extraBox);
}

function renderSelectedControls() {
  const promptBar = document.querySelector(".stage-prompt-bar");
  const note = $("selectionNote");
  const inline = $("selectedInlineControls");
  const statsRow = $("selectedStatsRow");
  promptBar.classList.remove("active", "targeting");

  const hasSel = Boolean(selectedLiveCard && cards.includes(selectedLiveCard));
  const hasPlace = Boolean(pendingPlacement && cards.includes(pendingPlacement.card));
  const c = hasSel ? selectedLiveCard : null;

  if (replaceTarget && cards.includes(replaceTarget)) {
    promptBar.classList.add("targeting");
    note.textContent = `裏側カードを確定中 (${cardZoneSummary(replaceTarget)})：右の検索から公開されたカードをクリック`;
    inline.classList.remove("hidden");
    statsRow.classList.add("hidden");
  } else if (hasPlace) {
    promptBar.classList.add("targeting");
    note.textContent = `${pendingPlacement.modeLabel}: ${pendingPlacement.card.name} — 緑色に光った空き枠をクリックして配置`;
    inline.classList.remove("hidden");
    statsRow.classList.add("hidden");
  } else if (c) {
    promptBar.classList.add("active");
    note.textContent = `移動中: ${c.name || "裏側カード"} [${cardZoneSummary(c)}] — 移動先の空き枠・墓地・除外をクリック`;
    inline.classList.remove("hidden");
    if (c.zone === "mzone" && c.code) {
      statsRow.classList.remove("hidden");
      $("selAtk").value = c.atk ?? "";
      $("selDef").value = c.def ?? "";
    } else {
      statsRow.classList.add("hidden");
    }
  } else if (liveTarget) {
    promptBar.classList.add("targeting");
    const who = liveTarget.owner === "self" ? "自分" : "相手";
    const zName = zoneNames[liveTarget.zone] || liveTarget.zone;
    const slotTxt = liveTarget.slot !== undefined ? ` (${slotLabel(liveTarget.zone, liveTarget.slot)})` : "";
    note.textContent = `追加先を指定中: ${who} ${zName}${slotTxt} — 右パネルのカードをクリックして配置`;
    inline.classList.remove("hidden");
    statsRow.classList.add("hidden");
  } else {
    note.textContent = "カードをクリックで召喚・効果発動・移動 ／ 空き枠クリックでカード配置";
    inline.classList.add("hidden");
    statsRow.classList.add("hidden");
  }
}

function renderSideZones(players, ownSeat) {
  const specs = [
    { owner: "opponent", seat: 1 - ownSeat, zone: "grave", box: "oppGraveBox", count: "oppGraveCount", strip: "oppGraveStrip" },
    { owner: "opponent", seat: 1 - ownSeat, zone: "removed", box: "oppRemovedBox", count: "oppRemovedCount", strip: "oppRemovedStrip" },
    { owner: "self", seat: ownSeat, zone: "grave", box: "selfGraveBox", count: "selfGraveCount", strip: "selfGraveStrip" },
    { owner: "self", seat: ownSeat, zone: "removed", box: "selfRemovedBox", count: "selfRemovedCount", strip: "selfRemovedStrip" },
    { owner: "self", seat: ownSeat, zone: "extra", box: "selfExtraBox", count: "selfExtraCount", strip: "selfExtraStrip" },
  ];

  for (const sp of specs) {
    const list = players[sp.seat][sp.zone] || [];
    $(sp.count).textContent = String(list.length);
    const box = $(sp.box);
    const strip = $(sp.strip);
    box.classList.toggle(
      "pile-drop-ready",
      Boolean(selectedLiveCard && selectedLiveCard.owner === sp.owner && selectedLiveCard.zone !== sp.zone)
    );
    box.classList.toggle(
      "pile-targeted",
      Boolean(liveTarget && liveTarget.owner === sp.owner && liveTarget.zone === sp.zone)
    );
    strip.replaceChildren();
    if (!list.length) {
      strip.appendChild(node("span", "なし", "pile-strip-empty"));
      continue;
    }
    for (const card of list) {
      const tile = createCardTile(card, [], false);
      if (selectedLiveCard && card.liveSource === selectedLiveCard) {
        tile.classList.add("live-selected");
      }
      strip.appendChild(tile);
    }
  }

  $("selfHandCount").textContent = String((players[ownSeat].hand || []).length);
  $("oppHandTitleCount").textContent = String((players[1 - ownSeat].hand || []).length);
  $("selfHandBox").classList.toggle(
    "pile-drop-ready",
    Boolean(selectedLiveCard && selectedLiveCard.owner === "self" && selectedLiveCard.zone !== "hand")
  );
  $("selfHandBox").classList.toggle(
    "pile-targeted",
    Boolean(liveTarget && liveTarget.owner === "self" && liveTarget.zone === "hand")
  );
}

function renderVisualBoard() {
  const host = $("visualBoard");
  if (!host) return;
  if (!el("duelGrid")) mountLiveBoardStructure(host);
  if (selectedLiveCard && !cards.includes(selectedLiveCard)) selectedLiveCard = null;
  if (pendingPlacement && !cards.includes(pendingPlacement.card)) pendingPlacement = null;
  if (replaceTarget && !cards.includes(replaceTarget)) replaceTarget = null;

  const ownSeat = $("own_first").value === "true" ? 0 : 1;
  const deckLabel = $("deck").selectedOptions[0]?.textContent || "自分のデッキ";
  const players = {};

  for (const [owner, seat] of [["self", ownSeat], ["opponent", 1 - ownSeat]]) {
    const p = {
      ctrl: "human",
      ctrl_label: owner === "self" ? "自分" : "相手",
      deck_name: owner === "self" ? deckLabel : "相手（手札非公開）",
      lp: Number($(owner === "self" ? "own_lp" : "opp_lp").value) || 0,
      deck_count: Number($(owner === "self" ? "own_deck_count" : "opp_deck_count").value) || 0,
      hand: [],
      mzone: Array(7).fill(null),
      szone: Array(8).fill(null),
      grave: [],
      removed: [],
      extra: [],
    };
    for (const zone of Object.keys(zoneNames)) {
      const list = cards.filter((c) => c.owner === owner && c.zone === zone);
      for (const [i, c] of list.entries()) {
        const meta = liveCardMeta.get(c.code) || {};
        const card = {
          ...meta,
          ...c,
          visible: Boolean(c.code),
          frame: meta.frame || "effect",
          controller: seat,
          sequence: ["mzone", "szone"].includes(zone) ? c.slot : i,
          defense_pos: zone === "mzone" && (c.position === 4 || c.position === 8),
          face_down: c.position === 8,
          location: LIVE_LOC[zone] || 0,
          liveSource: c,
        };
        if (["mzone", "szone"].includes(zone)) {
          p[zone][c.slot] = card;
        } else {
          p[zone].push(card);
        }
      }
    }
    if (owner === "opponent") {
      const handCount = Math.max(0, Math.min(60, Number($("opp_hand_count").value) || 0));
      const extraCount = Math.max(0, Math.min(15, Number($("opp_extra_count").value) || 0));
      p.hand = Array.from({ length: handCount }, (_, i) => ({
        code: 0,
        visible: false,
        controller: seat,
        sequence: i,
        frame: "facedown",
      }));
      p.extra = Array.from({ length: extraCount }, (_, i) => ({
        code: 0,
        visible: false,
        controller: seat,
        sequence: i,
        frame: "facedown",
      }));
    }
    players[seat] = p;
  }

  currentState = {
    viewer: ownSeat,
    players,
    turn_player: $("own_turn").value === "true" ? ownSeat : 1 - ownSeat,
    to_play: $("own_turn").value === "true" ? ownSeat : 1 - ownSeat,
    turn_count: Number($("turn").value) || 1,
    phase_name: $("phase").selectedOptions[0].textContent,
    actions: [],
    show_hint: false,
    done: false,
    mode: "live",
    to_play_ctrl: "human",
  };

  renderDuelBoard(currentState);

  for (const tile of host.querySelectorAll(".card-tile")) {
    const src = tile.arenaCard?.liveSource;
    if (!src) continue;
    if (src === selectedLiveCard || src === pendingPlacement?.card) tile.classList.add("live-selected");
    if (src.disabled) tile.classList.add("live-negated");
    if (src.position === 8 && ["mzone", "szone", "removed"].includes(src.zone) && src.code) {
      const badge = node("div", "裏", "card-badge-mat");
      badge.style.left = "2px";
      badge.style.right = "auto";
      tile.appendChild(badge);
    }
  }

  // Highlight valid slots when moving or placing a card
  const activeMoveCard = pendingPlacement?.card || selectedLiveCard;
  if (activeMoveCard) {
    const targetOwnerSeat = activeMoveCard.owner === "self" ? ownSeat : 1 - ownSeat;
    const allowedZone = pendingPlacement ? pendingPlacement.targetZone : null;
    const maxM = pendingPlacement && !pendingPlacement.allowEmz ? 5 : 7;
    const maxS = 5;
    for (const slotEl of host.querySelectorAll(`.zone-slot[data-owner="${targetOwnerSeat}"]`)) {
      if (slotEl.classList.contains("spacer")) continue;
      const z = slotEl.dataset.zone;
      const s = Number(slotEl.dataset.slot);
      if (allowedZone && z !== allowedZone) continue;
      if (z === "mzone" && s >= maxM) continue;
      if (z === "szone" && s >= maxS && !pendingPlacement) {
        // allow field slot 5 during generic move
      } else if (z === "szone" && s >= maxS && pendingPlacement) {
        continue;
      }
      const occupied = cards.some(
        (x) => x !== activeMoveCard && x.owner === activeMoveCard.owner && x.zone === z && x.slot === s
      );
      if (!occupied) {
        slotEl.classList.add("place-selectable");
      }
    }
  }

  if (liveTarget && ["mzone", "szone"].includes(liveTarget.zone) && liveTarget.slot !== undefined) {
    const seatOwner = liveTarget.owner === "self" ? ownSeat : 1 - ownSeat;
    const slotEl = host.querySelector(
      `.zone-slot[data-owner="${seatOwner}"][data-zone="${liveTarget.zone}"][data-slot="${liveTarget.slot}"]`
    );
    if (slotEl) slotEl.classList.add("live-target-slot");
  }

  renderSideZones(players, ownSeat);
  renderSelectedControls();
}

function initVisualBoard() {
  $("pileModalClose").onclick = () => el("pileModal").classList.add("hidden");
  $("pileModalCloseBg").onclick = () => el("pileModal").classList.add("hidden");

  document.addEventListener("click", (ev) => {
    const pop = el("cardPopover");
    if (!pop.classList.contains("hidden") && !pop.contains(ev.target)) {
      closePopover();
    }
  });

  $("clearSelection").onclick = () => {
    selectedLiveCard = null;
    pendingPlacement = null;
    liveTarget = null;
    replaceTarget = null;
    renderVisualBoard();
  };

  for (const [inputId, key] of [["selAtk", "atk"], ["selDef", "def"]]) {
    $(inputId).onchange = (e) => {
      if (!selectedLiveCard) return;
      pushUndo();
      if (e.target.value === "") {
        delete selectedLiveCard[key];
      } else {
        selectedLiveCard[key] = Number(e.target.value);
      }
      renderVisualBoard();
      changed();
    };
  }
}
