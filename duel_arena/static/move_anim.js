// Card movements (2026-12-27, from the user's reference video): when the game moves on, a card that appears in a new place slides there
// from where it was, so searches, summons and cards sent to the GY can be followed by eye. Display only: a fixed ghost image
// over the board (the tiles sit in clipping containers); face-down / hidden cards are never animated.
const moveAnim = (() => {
  const MAX = 8;
  const reduced = window.matchMedia ? window.matchMedia("(prefers-reduced-motion: reduce)") : { matches: false };
  let last = { session: null, step: -1 };
  const keyOf = (c) => `${c.controller}:${c.location}:${c.sequence}:${c.code}`;

  function capture() {
    const map = new Map();
    for (const t of document.querySelectorAll("#arenaBoardHost .card-tile")) {
      const c = t.arenaCard;
      if (!c || !c.visible || !c.code) continue;
      const r = t.getBoundingClientRect();
      if (r.width) map.set(keyOf(c), { tile: t, card: c, x: r.left + r.width / 2, y: r.top + r.height / 2 });
    }
    return map;
  }

  function play(before, state) {
    const forward = state.session_id === last.session && state.step_count > last.step && state.step_count - last.step <= 3;
    last = { session: state.session_id, step: state.step_count };
    if (!forward || reduced.matches || document.hidden) return;
    const after = capture();
    const gone = [...before.entries()].filter(([k]) => !after.has(k)).map(([, v]) => v);
    const ms = typeof aiSpeed !== "undefined" && aiSpeed === "fast" ? 130 : 280;
    let n = 0;
    for (const [k, to] of after) {
      if (before.has(k) || n >= MAX) continue;
      const i = gone.findIndex((g) => g.card.code === to.card.code);
      let from = i >= 0 ? gone.splice(i, 1)[0] : null;
      if (from && from.card.controller === to.card.controller && from.card.location === to.card.location
        && (to.card.location === 0x02 || to.card.location === 0x40)) continue; // only the order in the hand / EX deck changed
      if (!from) { // not seen before: from that player's deck counter
        const bar = el(to.card.controller === state.viewer ? "bottomPlayerBar" : "topPlayerBar");
        const chip = bar && bar.querySelector(".pile-btn");
        const r = chip && chip.getBoundingClientRect();
        if (!r || !r.width) continue;
        from = { x: r.left + r.width / 2, y: r.top + r.height / 2 };
      }
      if (Math.hypot(from.x - to.x, from.y - to.y) < 12) continue;
      n += 1;
      const w = to.tile.offsetWidth, h = to.tile.offsetHeight;
      const ghost = document.createElement("img");
      ghost.className = "move-ghost";
      ghost.alt = "";
      ghost.src = `/card-images/${to.card.code}.jpg`;
      ghost.style.width = `${w}px`;
      ghost.style.height = `${h}px`;
      document.body.appendChild(ghost);
      const at = (p) => `translate(${p.x - w / 2}px, ${p.y - h / 2}px)`;
      to.tile.classList.add("move-arriving");
      const done = () => { ghost.remove(); to.tile.classList.remove("move-arriving"); };
      ghost.onerror = done;
      const a = ghost.animate([{ transform: at(from) }, { transform: at(to) }], { duration: ms, easing: "cubic-bezier(.3,.7,.3,1)" });
      a.onfinish = done;
      a.oncancel = done;
    }
  }
  return { capture, play };
})();
