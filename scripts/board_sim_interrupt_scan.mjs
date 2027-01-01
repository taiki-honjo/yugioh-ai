// 盤面シミュレーターのエンジン（WASM）で、相手に手札誘発を持たせて手順を再生し、撃てる場面（窓）と、撃った直後の局面を列挙する。
// board_sim_interrupt_eval.py が、通信を断った bwrap の中で動かす。探索はしない（探索は board_sim_search.mjs）。
//
//   node board_sim_interrupt_scan.mjs <エンジンのフォルダ>  < {"mode":..., "deck":[..],"hand":[..],"extra":[..], ...}
//
//   mode "windows": route, cases:[{code, opponent}]          → 誘発ごとに、窓の一覧 [{at, description}]。at は、次に入れる route の応答の番号
//   mode "fire":    route, cases:[{code, opponent, window}]  → 窓ごとに、相手の選択の組（variants）と、そこまでの全応答（prefix）
//   mode "check":   cases:[{opponent, prefix, answers}]      → prefix の後に自分の応答 answers を入れ、相手の選択の全通りで、処理が終わるまで進むか
//
// 手順の応答を使い切っても、チェーンや効果の処理が残っていれば、自分は何もせずに、次の自分のメインフェイズの操作待ちかターン終了まで進める（settle）。
//
// 相手の方針: 指定した窓のほかでは何も発動しない。誘発の処理で相手が選ぶもののうち、自分（先攻）のカードを選べるもの（対象・破壊など）と選択肢は、
// 選べる枚数（最小〜最大）も含めて全通りに分ける。相手自身のカードは上限まで先頭から選び、置き場所・表示形式は最初の合法なもの、処理の中の「はい・いいえ」は「はい」に決める。
import { readFileSync, readlinkSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const BUFFER = 65536;
const DUMMY_DECK = 20; // board_sim_replay.mjs と同じ
const MAX_RESPONSES = 1000; // board_sim_decode.py と同じ
const MAX_BRANCHES = 64; // 1 つの窓・1 回の確認での、相手の選択の組の上限。超えたら、黙って減らさずに失敗にする
const MAX_CASES = 4096;
const MAX_OUTPUT = 15 * 1024 * 1024;
const PILES = [['deck', 55], ['hand', 5], ['extra', 15]];
const CHAIN = 16, IDLE = 11, EFFECT_YES_NO = 12;

const hostNetNs = process.env.BOARD_SIM_HOST_NET_NS;
const currentNetNs = readlinkSync('/proc/self/ns/net');
const isNetNs = (v) => /^net:\[[0-9]+\]$/.test(v);
if (!hostNetNs || !isNetNs(hostNetNs) || !isNetNs(currentNetNs) || currentNetNs === hostNetNs) {
  throw new Error(`ネットワーク名前空間の隔離を確認できません (${currentNetNs}、ホスト ${hostNetNs})`);
}

const need = (ok, what) => { if (!ok) throw new Error(`入力が不正です: ${what}`); };
const isCount = (v, max) => Number.isInteger(v) && v >= 0 && v <= max;
const isCodes = (v, max) => Array.isArray(v) && v.length <= max && v.every((code) => isCount(code, 2 ** 32 - 1));
const isAnswers = (v) => Array.isArray(v) && v.length <= MAX_RESPONSES
  && v.every((r) => Number.isInteger(r) || (Array.isArray(r) && r.length > 0 && r.every((b) => isCount(b, 255))));
const input = JSON.parse(readFileSync(0, 'utf8'));
need(isCodes(input.deck, 60) && isCodes(input.hand, 60) && isCodes(input.extra, 15), 'deck・hand・extra');
need(['windows', 'fire', 'check'].includes(input.mode), 'mode');
need(Array.isArray(input.cases) && input.cases.length <= MAX_CASES, 'cases');
need(input.mode === 'check' || isAnswers(input.route), 'route');
for (const c of input.cases) {
  need(c.opponent && PILES.every(([name, size]) => isCodes(c.opponent[name] ?? [], size)), 'opponent');
  need(input.mode === 'check' ? isAnswers(c.prefix) && isAnswers(c.answers) : isCount(c.code, 2 ** 32 - 1), 'cases の中身');
  need(input.mode !== 'fire' || isCount(c.window, 2 ** 31), 'window');
}

const dir = resolve(process.argv[2]);
const { default: createEngine } = await import(pathToFileURL(`${dir}/search_engine.mjs`).href);
const M = await createEngine({ wasmBinary: readFileSync(`${dir}/search_engine.wasm`), print: () => {}, printErr: console.error });
const view = () => new DataView(M.HEAPU8.buffer);
const defsFile = readFileSync(`${dir}/defs.bin`);
const defsPtr = M._malloc(defsFile.length);
M.HEAPU8.set(defsFile, defsPtr);
const message = M._malloc(512);
const defs = M._se_defs_load(defsPtr, defsFile.length, message, 512);
if (!defs) throw new Error(`defs.bin を読めない: ${M.UTF8ToString(message)}`);
const buffer = M._malloc(BUFFER);

/** エンジンの問い合わせの読み取り（ygopro-core の MSG_*。並びは board_sim_decode.py の parse_prompt と同じ）。 */
class Reader {
  constructor(data) { this.data = data; this.view = new DataView(data.buffer, data.byteOffset, data.length); this.pos = 0; }
  u8() { return this.view.getUint8(this.pos++); }
  u32() { const v = this.view.getUint32(this.pos, true); this.pos += 4; return v; }
  card() { return { code: this.u32(), controller: this.u8(), location: this.u8(), sequence: this.u8() }; }
  cards() { return Array.from({ length: this.u8() }, () => { const c = this.card(); this.pos += 1; return c; }); }
}

class Game {
  constructor(opponent) {
    const piles = [[...input.deck, ...Array(DUMMY_DECK).fill(0)], input.hand, input.extra,
      ...PILES.map(([name, size]) => [...(opponent[name] ?? []), ...Array(size - (opponent[name] ?? []).length).fill(0)])];
    const args = piles.flatMap((codes) => {
      const ptr = M._malloc(Math.max(2, codes.length * 2));
      codes.forEach((code, i) => {
        const index = M._se_defs_find(defs, code);
        if (index < 0) throw new Error(`エンジンの定義に無いカード: ${code}`);
        view().setUint16(ptr + i * 2, index, true);
      });
      return [ptr, codes.length];
    });
    this.state = M._malloc(M._se_state_size());
    if (!this.state || !M._se_init(defs, this.state, 8000, 0, ...args, 0)) throw new Error('エンジンが盤面を作れなかった');
    M._se_set_random_first(this.state, 1);
    M._se_set_halt_turn_end(this.state, 1);
    M._se_run(defs, this.state);
    args.filter((_, i) => i % 2 === 0).forEach((ptr) => M._free(ptr));
    this.answers = [];
  }
  free() { M._free(this.state); }
  /** 今の問い合わせ。無ければ null。player は答える側。 */
  prompt() {
    const size = M._se_prompt(defs, this.state, buffer, BUFFER);
    if (!isCount(size, BUFFER)) throw new Error(`問い合わせサイズが不正です: ${size}`);
    if (!size) return null;
    const data = M.HEAPU8.slice(buffer, buffer + size), id = data[0];
    return { id, player: data[id === 23 ? 2 : 1], data };
  }
  respond(answer) {
    if (this.answers.length >= MAX_RESPONSES) throw new Error(`応答が多すぎる（上限 ${MAX_RESPONSES}）`);
    let ok;
    if (typeof answer === 'number') ok = M._se_respond_int(defs, this.state, answer) !== 0;
    else {
      const ptr = M._malloc(answer.length);
      M.HEAPU8.set(answer, ptr);
      ok = M._se_respond_bytes(defs, this.state, ptr, answer.length) !== 0;
      M._free(ptr);
    }
    if (ok) this.answers.push(answer);
    return ok;
  }
}

/** チェーンの問い合わせで、相手の手札の code が選べる位置。 */
function offered(prompt, code) {
  const r = new Reader(prompt.data);
  r.pos = 2;
  const count = r.u8(), out = [];
  r.pos += 9;
  for (let i = 0; i < count; i += 1) {
    r.pos += 2;
    const card = r.card();
    r.pos += 1;
    const description = r.u32();
    if (card.code === code && card.controller === 1 && card.location === 2) out.push({ index: i, description });
  }
  return out;
}

/** 場に無いカードと、同じモンスターの X素材は、同名なら区別しない。 */
const cardKey = ({ code, controller, location, sequence }) => `${controller}:${location}:${location & 12 ? sequence : ''}:${code}`;

function grouped(cards) {
  const out = new Map();
  cards.forEach((card, i) => out.set(cardKey(card), [...(out.get(cardKey(card)) ?? []), i]));
  return [...out.values()];
}

/** cards から min〜max 枚を選ぶ、区別できる組の全部。枚数の少ない順。 */
function combinations(cards, min, max) {
  const groups = grouped(cards), out = [];
  const visit = (g, left, picked) => {
    if (!left) {
      if (out.length >= MAX_BRANCHES) throw new Error(`相手の選択の組が多すぎます（上限 ${MAX_BRANCHES}）`);
      out.push(picked);
      return;
    }
    if (groups.slice(g).reduce((sum, group) => sum + group.length, 0) < left) return;
    for (let n = Math.min(left, groups[g].length); n >= 0; n -= 1) visit(g + 1, left - n, [...picked, ...groups[g].slice(0, n)]);
  };
  for (let size = min; size <= Math.min(max, cards.length); size += 1) visit(0, size, []);
  return out;
}

/** 誘発の処理で相手が選ぶもの。[{tries: [順に試す応答], show?: [記録する選択]}]。2 つ以上なら、全通りに分ける。 */
function opponentOptions(prompt) {
  const r = new Reader(prompt.data), { id } = prompt;
  r.pos = 2;
  const fixed = (...tries) => [{ tries }];
  const mine = (cards) => cards.some((card) => card.controller === 0);
  if (id === CHAIN) return fixed(-1, 0); // 使わない。断れない効果だけ、先頭を処理する
  if (id === EFFECT_YES_NO) return fixed(0, 1); // 任意の誘発効果（マグナムート②など）は使わない。探索中のエンジンの答え方と同じ
  if (id === 13) return fixed(1, 0);
  if (id === 15 || id === 20) {
    r.pos += 1;
    const min = r.u8(), max = r.u8(), cards = r.cards();
    if (mine(cards)) {
      return combinations(cards, min, max).map((picked) => (picked.length
        ? { tries: [[picked.length, ...picked]], show: picked.map((i) => cards[i]) } : { tries: [[0], -1], show: [{ none: true }] }));
    }
    const count = Math.min(max, cards.length);
    return fixed([count, ...Array(count).keys()]);
  }
  if (id === 26) {
    const stoppable = r.u8() + r.u8() > 0; // ここで選び終えるか、やめられる
    r.pos += 2;
    const cards = r.cards(), selected = r.cards();
    if (!mine([...cards, ...selected])) return cards.length ? fixed([1, 0], -1) : fixed(-1);
    // 1 枚ずつ選ぶ問い合わせ。選び終える場合も 1 通りとして分ける（選び直しはしない）
    return [...grouped(cards).map(([i]) => ({ tries: [[1, i]], show: [cards[i]] })),
      ...(stoppable || !cards.length ? [{ tries: [-1], show: selected.length ? [] : [{ none: true }] }] : [])];
  }
  if (id === 14) return Array.from({ length: r.u8() }, (_, i) => ({ tries: [i], show: [{ option: i }] }));
  if (id === 18 || id === 24) {
    const count = Math.max(1, r.u8()), mask = r.u32(), places = [];
    for (const [player, shift] of [[1, 0], [0, 16]]) {
      for (const [location, size, more] of [[4, 7, 0], [8, 6, 8]]) {
        for (let i = 0; i < size; i += 1) if (!((mask >>> (i + shift + more)) & 1)) places.push([player, location, i]);
      }
    }
    return fixed(places.slice(0, count).flat());
  }
  if (id === 19) {
    r.pos += 4;
    const choices = r.u8();
    return fixed(...[1, 2, 4, 8].filter((bit) => choices & bit));
  }
  throw new Error(`相手の選択に対応していない問い合わせです: MSG ${id}`);
}

/** 相手の選択を、全通り試す。play(game, answer) が 1 通り分を進め、答えるたびに answer() を呼ぶ。→ play の結果の一覧 */
function branches(opponent, play) {
  const out = [], todo = [[]];
  while (todo.length) {
    if (out.length >= MAX_BRANCHES) throw new Error(`相手の選択の組が多すぎます（上限 ${MAX_BRANCHES}）`);
    const chosen = todo.pop(), game = new Game(opponent);
    let asked = 0;
    const answer = (prompt) => {
      const options = opponentOptions(prompt), pick = chosen[asked] ?? 0;
      if (asked >= chosen.length) {
        chosen.push(0);
        for (let i = options.length - 1; i > 0; i -= 1) todo.push([...chosen.slice(0, asked), i]);
      }
      asked += 1;
      if (!options[pick]?.tries.some((a) => game.respond(a))) throw new Error(`相手の選択をエンジンが受け付けません: MSG ${prompt.id}`);
      return (options[pick].show ?? []).map((choice) => ({ ...choice, of: options.length }));
    };
    try { out.push(play(game, answer)); } finally { game.free(); }
  }
  return out;
}

/** 手順の応答を使い切った後の、自分への問い合わせ。何もせずに処理を進める。進められなければ（カードを選ぶ途中など）、理由を投げる。 */
function settle(game, prompt) {
  if (prompt.id === CHAIN && (game.respond(-1) || (prompt.data[2] === 1 && game.respond(0)))) return; // 断れない 1 つだけの効果は、そのまま処理する
  if (prompt.id === EFFECT_YES_NO && game.respond(0)) return;
  throw new Error(`手順の応答を使い切りましたが、処理の途中（MSG ${prompt.id}）で終わっています`);
}

/** 手順を、相手が何も使わずに再生する。最後の応答の後も、次の自分の操作待ちかターン終了まで進める。
 *  相手に誘発が示されるたびに seen(at, offer) を呼び、true なら止まる。 */
function walk(game, code, seen) {
  let at = 0;
  for (;;) {
    const prompt = game.prompt(), finished = at === input.route.length;
    if (!prompt && !finished) return { at, error: 'エンジンが応答を求めていません' };
    if (!prompt || (finished && prompt.player === 0 && prompt.id === IDLE)) return { at };
    if (prompt.player === 1) {
      const offer = prompt.id === CHAIN ? offered(prompt, code) : [];
      if (offer.length && seen(at, offer[0])) return { at, stopped: true };
      if (![-1, 0].some((a) => game.respond(a))) return { at, error: `相手への問い合わせ（MSG ${prompt.id}）を進められません` };
    } else if (finished) {
      try { settle(game, prompt); } catch (e) { return { at, error: e.message }; }
    } else if (game.respond(input.route[at])) at += 1;
    else return { at, error: 'エンジンがこの応答を受け付けませんでした' };
  }
}

function windows({ code, opponent }) {
  const game = new Game(opponent), out = [];
  const end = walk(game, code, (at, offer) => { out.push({ at, description: offer.description }); });
  game.free();
  return { windows: out, error: end.error ? `誘発を持たせた再生が、応答 ${end.at} で止まりました: ${end.error}` : null };
}

/** 窓で 1 回だけ撃つ。自分にチェーンの機会があれば、その局面（prefix）と、チェーンせずに処理を終えた局面（outcomes）の両方を返す。 */
function fire({ code, opponent, window }) {
  const ends = branches(opponent, (game, answer) => {
    let n = 0, offer = null;
    const { at, stopped, error } = walk(game, code, (_, o) => { offer = o; n += 1; return n > window; });
    if (!stopped) throw new Error(`${window + 1} 番目の窓がありません${error ? `: ${error}` : ''}`);
    const fired = game.answers.length, choices = [], later = [];
    if (!game.respond(offer.index)) throw new Error('誘発の発動をエンジンが受け付けません');
    let chain = null;
    for (;;) {
      const prompt = game.prompt();
      if (prompt?.player === 1) { (chain ? later : choices).push(...answer(prompt)); continue; }
      if (prompt?.id === CHAIN && !chain) {
        chain = [...game.answers];
        if (game.respond(-1)) continue;
      }
      return { at, fired, choices, later, chain, prefix: [...game.answers], ended: !prompt };
    }
  });
  const groups = new Map();
  for (const e of ends) {
    const own = { prefix: e.prefix, choices: e.later, ended: e.ended };
    if (!e.chain || e.chain.length === e.prefix.length) { // チェーンの機会が無い（断れないチェーンも、そのまま探索に渡す）
      groups.set(JSON.stringify(e.prefix), { prefix: e.prefix, choices: [...e.choices, ...e.later], ended: e.ended, outcomes: [] });
      continue;
    }
    const key = JSON.stringify(e.chain);
    if (!groups.has(key)) groups.set(key, { prefix: e.chain, choices: e.choices, ended: false, outcomes: [] });
    groups.get(key).outcomes.push(own);
  }
  return { at: ends[0].at, fired: ends[0].fired, variants: [...groups.values()] };
}

/** 自分の応答を順に入れ、使い切ったら、次の自分の操作待ちかターン終了まで進める。相手の選択の全通りでそこまで進めば ok。
 *  dependent は、受け付けられない応答があったが、相手の選択によっては最後まで進むこと。routes の responses は相手の応答も含む全応答、answers は自分の応答（使い切った後に進めた分も含む）。 */
function check({ opponent, prefix, answers }) {
  let error = null;
  const routes = branches(opponent, (game, answer) => {
    if (!prefix.every((a) => game.respond(a))) throw new Error('始める局面を作れません');
    const own = [];
    for (let i = 0; ;) {
      const prompt = game.prompt();
      if (prompt?.player === 1) { answer(prompt); continue; }
      if (i === answers.length) {
        if (!prompt || prompt.id === IDLE) return { responses: game.answers, answers: [...answers, ...own] };
        settle(game, prompt);
        own.push(game.answers.at(-1));
        continue;
      }
      if (!prompt || !game.respond(answers[i])) { error ??= `自分の応答 ${i} を受け付けません`; return null; }
      i += 1;
    }
  });
  return error ? { ok: false, error, dependent: routes.some(Boolean), routes: [] } : { ok: true, error: null, dependent: false, routes };
}

const run = { windows, fire, check }[input.mode];
const results = input.cases.map((c) => {
  try { return run(c); } catch (e) { return { failed: String(e?.message ?? e).slice(0, 2000) }; }
});
const text = JSON.stringify({ results });
if (Buffer.byteLength(text) > MAX_OUTPUT) throw new Error(`出力が大きすぎる（上限 ${MAX_OUTPUT} バイト）`);
process.stdout.write(text);
