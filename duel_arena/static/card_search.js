// カード検索 (user request 2026-11-19): every card of the engine DB + the latest Japanese DB (duel_arena/card_data),
// with images (duel_arena/card_images). Cards only in the latest DB are marked 「未対応（対戦では使えない）」.
let csTimer = null;

function csOpen() {
  let m = document.getElementById("cardSearchModal");
  if (!m) {
    m = document.createElement("div");
    m.id = "cardSearchModal";
    m.className = "cs-modal";
    m.innerHTML = `
      <div class="cs-box">
        <div class="cs-head">
          <input id="csQuery" class="cs-input" type="search" placeholder="カード名・テーマ名（例：烙印、閃刀、ドラゴンテイル）" />
          <label class="cs-opt"><input type="checkbox" id="csInText" /> 効果テキストも</label>
          <label class="cs-opt"><input type="checkbox" id="csOnlyNew" /> 新カードのみ</label>
          <button class="btn" id="csClose" type="button">閉じる ✕</button>
        </div>
        <div class="cs-status" id="csStatus"></div>
        <div class="cs-main">
          <div class="cs-grid" id="csGrid"></div>
          <div class="cs-detail" id="csDetail">カードを選ぶと効果が表示されます。</div>
        </div>
      </div>`;
    document.body.appendChild(m);
    m.addEventListener("click", (ev) => { if (ev.target === m) csClose(); });
    document.getElementById("csClose").addEventListener("click", csClose);
    const run = () => { clearTimeout(csTimer); csTimer = setTimeout(csSearch, 250); };
    document.getElementById("csQuery").addEventListener("input", run);
    document.getElementById("csInText").addEventListener("change", run);
    document.getElementById("csOnlyNew").addEventListener("change", run);
    document.addEventListener("keydown", (ev) => { if (ev.key === "Escape") csClose(); });
  }
  m.classList.remove("hidden");
  document.getElementById("csQuery").focus();
  csSearch();
}

function csClose() {
  const m = document.getElementById("cardSearchModal");
  if (m) m.classList.add("hidden");
}

async function csSearch() {
  const q = document.getElementById("csQuery").value.trim();
  const params = new URLSearchParams({ q, limit: "120" });
  if (document.getElementById("csInText").checked) params.set("in", "text");
  if (document.getElementById("csOnlyNew").checked) params.set("only", "new");
  const status = document.getElementById("csStatus");
  let data;
  try {
    const r = await fetch(`/api/cards/search?${params}`);
    data = await r.json();
  } catch (e) {
    status.textContent = "検索に失敗しました";
    return;
  }
  status.textContent = `${data.total} 件${data.total > data.cards.length ? `（先頭 ${data.cards.length} 件を表示）` : ""}・最新DBの新カード ${data.new_in_latest_db} 枚`;
  const grid = document.getElementById("csGrid");
  grid.innerHTML = "";
  for (const c of data.cards) {
    const t = document.createElement("div");
    t.className = `cs-card frame-${c.frame}${c.playable ? "" : " not-playable"}`;
    t.title = c.name;
    t.innerHTML = (c.has_image
      ? `<img src="/card-images/${c.code}.jpg" alt="" loading="lazy" onerror="this.remove()" />`
      : `<div class="cs-noimg">${escapeHtml(c.name)}</div>`) +
      (c.playable ? "" : `<span class="cs-new">新</span>`);
    t.addEventListener("click", () => csShow(c));
    grid.appendChild(t);
  }
  if (data.cards.length === 1) csShow(data.cards[0]);
}

function csShow(c) {
  const tags = [];
  if (c.type_label) tags.push(c.type_label);
  if (c.attribute) tags.push(`${c.attribute}属性`);
  if (c.race) tags.push(c.race);
  if (c.level > 0) tags.push(c.frame === "link" ? `LINK-${c.level}` : c.frame === "xyz" ? `★${c.level}` : `Lv.${c.level}`);
  if (c.frame !== "spell" && c.frame !== "trap" && c.atk !== null && c.atk !== undefined) {
    tags.push(`ATK ${c.atk < 0 ? "?" : c.atk} / DEF ${c.frame === "link" ? "-" : c.def < 0 ? "?" : c.def}`);
  }
  document.getElementById("csDetail").innerHTML = `
    ${c.has_image ? `<img class="cs-detail-img" src="/card-images/${c.code}.jpg" alt="" onerror="this.remove()" />` : ""}
    <div class="insp-title frame-${c.frame}">${escapeHtml(c.name)}</div>
    <div class="insp-meta">${tags.map((t) => `<span class="insp-tag">${escapeHtml(t)}</span>`).join("")}</div>
    ${c.playable ? "" : `<div class="cs-warn">最新DBのみのカード：表示用（対戦エンジンには未対応）</div>`}
    <div class="insp-desc">${escapeHtml(c.desc || "")}</div>
    <div class="cs-code">カードID ${c.code}</div>`;
}

document.addEventListener("DOMContentLoaded", () => {
  const b = document.getElementById("btnCardSearch");
  if (b) b.addEventListener("click", csOpen);
});
