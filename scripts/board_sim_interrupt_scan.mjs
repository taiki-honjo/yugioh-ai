// 盤面シミュレーターのエンジン（WASM）で、相手に手札誘発を持たせて手順を再生し、撃てる場面（窓）と、撃った直後の局面を列挙する。
// board_sim_interrupt_eval.py が、通信を断った bwrap の中で動かす。探索はしない（探索は board_sim_search.mjs）。
//
//   node board_sim_interrupt_scan.mjs <エンジンのフォルダ>  < {"mode":..., "deck":[..],"hand":[..],"extra":[..], ...}
//
//   mode "windows": route, cases:[{code, opponent}]          → 誘発ごとに、窓の一覧 [{at, description}]。at は、次に入れる route の応答の番号
//   mode "fire":    route, cases:[{code, opponent, window}]  → 窓ごとに、相手の選択の組（variants）と、そこまでの全応答（prefix）
//   mode "check":   cases:[{opponent, prefix, answers}]      → prefix の後に自分の応答 answers を入れ、相手の選択の全通りで最後まで進むか
//
// 相手の方針: 指定した窓のほかでは何も発動しない。誘発の処理で相手が選ぶもののうち、自分（先攻）のカードを選ぶもの（対象・破壊など）と選択肢は
// 全通りに分ける。相手自身のカードは上限まで先頭から選び、置き場所・表示形式は最初の合法なもの、処理の中の「はい・いいえ」は「はい」に決める。
import { readFileSync, readlinkSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const BUFFER = 65536;
const DUMMY_DECK = 20; // board_sim_replay.mjs と同じ
const MAX_RESPONSES = 1000; // board_sim_decode.py と同じ
const MAX_BRANCHES = 64; // 1 つの窓・1 回の確認での、相手の選択の組の上限
const MAX_CASES = 4096;
const MAX_OUTPUT = 15 * 1024 * 1024;
const PILES = [['deck', 55], ['hand', 5], ['extra', 15]];
const CHAIN = 16;

const hostNetNs = process.env.BOARD_SIM_HOST_NET_NS;
const currentNetNs = readlinkSync('/proc/self/ns/net');
if (!hostNetNs || !/^net:\[[0-9]+\]$/.test(currentNetNs) || currentNetNs === hostNetNs) {
  throw new Error(`ネットワーク名前空間の隔離を確認できません (${currentNetNs})`);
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

/** 誘発の処理で相手が選ぶもの。[{tries: [順に試す応答], card?|option?}]。2 つ以上なら、全通りに分ける。 */
function opponentOptions(prompt) {
  const r = new Reader(prompt.data), { id } = prompt;
  r.pos = 2;
  const fixed = (...tries) => [{ tries }];
  // 自分（先攻）のカードは 1 枚ずつ。場に無いカードは、同名なら 1 通りにまとめる
  const mine = (cards) => {
    const out = new Map();
    cards.forEach((card, i) => {
      const key = `${card.location}:${card.location & 12 ? card.sequence : card.code}`;
      if (card.controller === 0 && !out.has(key)) out.set(key, { tries: [[1, i]], card });
    });
    return [...out.values()];
  };
  if (id === CHAIN) return fixed(-1, 0); // 使わない。断れない効果だけ、先頭を処理する
  if (id === 12) return fixed(0, 1); // 任意の誘発効果（マグナムート②など）は使わない。探索中のエンジンの答え方と同じ
  if (id === 13) return fixed(1, 0);
  if (id === 15 || id === 20) {
    r.pos += 1;
    const min = r.u8(), max = r.u8(), cards = r.cards();
    if (min <= 1 && mine(cards).length) return mine(cards);
    const count = cards.every((c) => c.controller === 1) ? Math.min(max, cards.length) : min;
    return fixed([count, ...Array(count).keys()]);
  }
  if (id === 26) {
    r.pos += 4;
    const cards = r.cards();
    return mine(cards).length ? mine(cards) : cards.length ? fixed([1, 0], -1) : fixed(-1);
  }
  if (id === 14) return Array.from({ length: r.u8() }, (_, i) => ({ tries: [i], option: i }));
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
      const { card, option } = options[pick];
      return options.length > 1 || card ? [{ ...(card ?? { option }), of: options.length }] : [];
    };
    try { out.push(play(game, answer)); } finally { game.free(); }
  }
  return out;
}

/** 手順を、相手が何も使わずに再生する。相手に誘発が示されるたびに seen(at, offer, game) を呼び、true なら止まる。 */
function walk(game, code, seen) {
  let at = 0;
  while (at < input.route.length) {
    const prompt = game.prompt();
    if (!prompt) return { at, error: 'エンジンが応答を求めていません' };
    if (prompt.player === 1) {
      const offer = prompt.id === CHAIN ? offered(prompt, code) : [];
      if (offer.length && seen(at, offer[0])) return { at, stopped: true };
      if (![-1, 0].some((a) => game.respond(a))) return { at, error: `相手への問い合わせ（MSG ${prompt.id}）を進められません` };
    } else if (game.respond(input.route[at])) at += 1;
    else return { at, error: 'エンジンがこの応答を受け付けませんでした' };
  }
  return { at };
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

/** 自分の応答を順に入れる。相手の選択の全通りで、どの応答も受け付けられ、使い切れば ok。routes は、相手の応答も含む全応答。 */
function check({ opponent, prefix, answers }) {
  let error = null;
  const routes = branches(opponent, (game, answer) => {
    if (error) return null;
    if (!prefix.every((a) => game.respond(a))) { error = '始める局面を作れません'; return null; }
    for (let i = 0; ;) {
      const prompt = game.prompt();
      if (prompt?.player === 1) { answer(prompt); continue; }
      if (i === answers.length) return game.answers;
      if (!prompt || !game.respond(answers[i])) { error = `自分の応答 ${i} を受け付けません`; return null; }
      i += 1;
    }
  });
  return error ? { ok: false, error, routes: [] } : { ok: true, error: null, routes };
}

const run = { windows, fire, check }[input.mode];
const results = input.cases.map((c) => {
  try { return run(c); } catch (e) { return { failed: String(e?.message ?? e).slice(0, 2000) }; }
});
const text = JSON.stringify({ results });
if (Buffer.byteLength(text) > MAX_OUTPUT) throw new Error(`出力が大きすぎる（上限 ${MAX_OUTPUT} バイト）`);
process.stdout.write(text);
