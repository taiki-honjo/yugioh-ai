// 盤面シミュレーターのエンジン（WASM）で、初手から目標盤面までの手順を探す。board_sim_search.py が、通信を断った bwrap の中で動かす。
//
//   node board_sim_search.mjs <エンジンのフォルダ>  < {"deck":[..],"hand":[..],"extra":[..],"goal":{"field":[..],"hand":[..],"grave":[..],"removed":[..]},
//        "zones":null|[..],"monsters":[..],"timeout_ms":60000,"max_nodes":0,"max_iterations":0}
//
// 省略できる "opponent":{"deck":[..],"hand":[..],"extra":[..]}（相手に持たせるカード）と "prefix":[応答..]（相手の応答も含む）を付けると、
// 初手からではなく、prefix を入れ終えた局面から探す（board_sim_interrupt_eval.py 用）。このとき筋書きは初手からのものしか作れないので使わない。
// 探索中の相手への問い合わせはエンジンが自分で答え（発動できるものは使わない）、見つけた手順には自分の応答だけが入る。
//
// deck・hand・extra は再生（board_sim_replay.mjs）と同じ積み方（deck は初手を抜いた残り、未対応のカードは 0）。monsters は目標の場のうちモンスターの番号。
// max_nodes と max_iterations は 0 なら上限なし。出力は {"status":"found"|"not_found"|"timeout"|"error","routes":[手順の候補...],...} の JSON。
// 候補が本当に目標を満たすかは、board_sim_search.py が別に再生して確かめる。
//
// 呼び出しの手順・構造体の並び・フラグ・上限は、サイトの search.worker（2026-12-31 版）に合わせている。サイトは探索と「筋書き作り」を 2 つの
// Worker で同時に動かすが、ここでは 1 スレッドで 探索 → 筋書き作り → 筋書きを渡して探索の続き の順に動かす。
import { readFileSync, readlinkSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const DUMMY_DECK = 20; // サイトがデッキへ足す「不明なカード」の枚数（board_sim_decode.py と同じ）
const MAX_RESPONSES = 1000; // board_sim_decode.py と同じ
const MAX_ROUTES = 8; // 返す候補の上限
const MAX_REPORT = 16 * 1024 * 1024; // エンジンの報告（文字列）の上限
const MAX_OUTPUT = 1024 * 1024; // board_sim_search.py の MAX_STDOUT と同じ
const MAX_TIMEOUT_MS = 24 * 3600 * 1000;
const SLICE = 0.5; // 1 回の呼び出しで探す秒数。ノード数と反復の上限は、この区切りで見る
const SEARCH_MEMORY = 512 * 2 ** 20; // 探索 1 段あたり（サイトと同じ）
const SEARCH_MEMORY_MB = 1400; // 探索側の WASM 全体
const PLAN_MEMORY_MB = 1024; // 筋書き作り側の WASM 全体（サイトは端末により 512 か 1536）
const COMBINATIONS = [12, 255]; // 1 段目は組み合わせを絞り、2 段目で広げる（サイトと同じ）
const FLAGS = 1 | 256 | 134217728; // MERGE | PROSPECT | GOAL_STOP
const FIRST_SHARE = 0.25; // 筋書きを作る前の探索に使う時間の割合
const PLAN_SHARE = 0.35; // 筋書き作りに使う時間の割合
const WHERE = { hand: 1, mzone: 2, szone: 4, grave: 8, removed: 16 }; // 探索の目標の場所
const PLACE = { hand: 2, mzone: 4, szone: 8, grave: 16, removed: 32 }; // 筋書き作りの目標の場所
const GROUPS = ['field', 'hand', 'grave', 'removed'];
const SEARCH_API = ['_se_defs_load', '_se_defs_find', '_se_state_size', '_se_init', '_se_run', '_se_set_random_first', '_se_set_halt_turn_end',
  '_se_search_report', '_se_search_end', '_sew_search_begin', '_sew_search_guide', '_sew_search_continue'];
const PLAN_API = ['_se_plan_deck_new', '_se_plan_deck_free', '_se_planner_new', '_sew_planner_solve', '_sew_planner_continue', '_sew_planner_steps'];

const hostNetNs = process.env.BOARD_SIM_HOST_NET_NS;
const currentNetNs = readlinkSync('/proc/self/ns/net');
const isNetNs = (v) => /^net:\[[0-9]+\]$/.test(v);
if (!hostNetNs || !isNetNs(hostNetNs) || !isNetNs(currentNetNs) || currentNetNs === hostNetNs) {
  throw new Error(`ネットワーク名前空間の隔離を確認できません (${currentNetNs}、ホスト ${hostNetNs})`);
}

const isCount = (v, max) => Number.isInteger(v) && v >= 0 && v <= max;
const isCodes = (v, max) => Array.isArray(v) && v.length <= max && v.every((code) => isCount(code, 2 ** 32 - 1));
const need = (ok, what) => { if (!ok) throw new Error(`入力が不正です: ${what}`); };
const input = JSON.parse(readFileSync(0, 'utf8'));
need(isCodes(input.deck, 60) && isCodes(input.hand, 60) && isCodes(input.extra, 15) && isCodes(input.monsters, 75), 'deck・hand・extra・monsters');
need(input.goal && GROUPS.every((g) => isCodes(input.goal[g], 75)) && GROUPS.some((g) => input.goal[g].length), 'goal');
need(input.zones === null || (isCodes(input.zones, 13) && input.zones.length === input.goal.field.length && input.zones.every((z) => z <= 12)), 'zones');
need(isCount(input.timeout_ms, MAX_TIMEOUT_MS) && input.timeout_ms > 0, 'timeout_ms');
need(isCount(input.max_nodes, Number.MAX_SAFE_INTEGER) && isCount(input.max_iterations, Number.MAX_SAFE_INTEGER), 'max_nodes・max_iterations');

const opponent = [['deck', 55], ['hand', 5], ['extra', 15]].map(([name, size]) => {
  const codes = input.opponent?.[name] ?? [];
  need(isCodes(codes, size), `opponent.${name}`);
  return [...codes, ...Array(size - codes.length).fill(0)];
});
const prefix = input.prefix ?? null;
need(prefix === null || (Array.isArray(prefix) && prefix.length <= MAX_RESPONSES && prefix.every((r) => Number.isInteger(r)
  || (Array.isArray(r) && r.length && r.every((v) => isCount(v, 255))))), 'prefix');

// WASM のメモリに上限を掛ける（超えるとエンジンの確保が失敗する）。探索と筋書き作りは別の実体なので、呼ぶ前に上限を切り替える
let memoryCap = SEARCH_MEMORY_MB;
const grow = WebAssembly.Memory.prototype.grow;
WebAssembly.Memory.prototype.grow = function (pages) {
  if (this.buffer.byteLength / 2 ** 20 + pages / 16 > memoryCap) throw new RangeError('WASM のメモリの上限');
  return grow.call(this, pages);
};

const dir = resolve(process.argv[2]);
const { default: createEngine } = await import(pathToFileURL(`${dir}/search_engine.mjs`).href);
const wasmBinary = readFileSync(`${dir}/search_engine.wasm`);
const defsFile = readFileSync(`${dir}/defs.bin`);

class Engine {
  static async create() {
    const engine = new Engine();
    const M = engine.M = await createEngine({ wasmBinary, print: () => {}, printErr: console.error });
    const missing = SEARCH_API.filter((name) => typeof M[name] !== 'function');
    if (missing.length) throw new Error(`この版のエンジンには探索の入口がありません: ${missing.join(' ')}`);
    const data = engine.bytes(defsFile), message = M._malloc(512);
    engine.defs = M._se_defs_load(data, defsFile.length, message, 512);
    if (!engine.defs) throw new Error(`defs.bin を読めない: ${M.UTF8ToString(message)}`);
    return engine;
  }
  view() { return new DataView(this.M.HEAPU8.buffer); }
  alloc(size) {
    const ptr = this.M._malloc(Math.max(4, size));
    if (!ptr) throw new Error('WASM のメモリが足りない');
    return ptr;
  }
  bytes(data) {
    const ptr = this.alloc(data.length);
    this.M.HEAPU8.set(data, ptr);
    return ptr;
  }
  u32(values) {
    const ptr = this.alloc(values.length * 4), view = this.view();
    values.forEach((v, i) => view.setUint32(ptr + i * 4, v, true));
    return ptr;
  }
  u16(codes) {
    const ptr = this.alloc(codes.length * 2), view = this.view();
    codes.forEach((code, i) => {
      const index = this.M._se_defs_find(this.defs, code);
      if (index < 0) throw new Error(`エンジンの定義に無いカード: ${code}`);
      view.setUint16(ptr + i * 2, index, true);
    });
    return ptr;
  }
}

/** 探索の目標。zones があれば場のカードは 1 枚ずつ場所を指定し、無ければ種類ごとに枚数で指定する。 */
function searchGoal() {
  const rows = [];
  for (const group of GROUPS) {
    const codes = input.goal[group];
    if (group === 'field' && input.zones) {
      input.zones.forEach((z, i) => rows.push([codes[i], z < 7 ? WHERE.mzone : WHERE.szone, 1, 0, 1 << (z < 7 ? z : z - 7)]));
      continue;
    }
    const where = group === 'field' ? WHERE.mzone | WHERE.szone : WHERE[group];
    for (const code of new Set(codes)) rows.push([code, where, codes.filter((c) => c === code).length, 0, 0]);
  }
  return rows;
}

/** 筋書き作りの目標。1 枚 1 行の [番号, 場所, 表側か, ゾーン]。 */
function planGoal() {
  const monsters = new Set(input.monsters);
  return GROUPS.flatMap((group) => input.goal[group].map((code, i) => {
    const mzone = group === 'field' && (input.zones ? input.zones[i] < 7 : monsters.has(code));
    const place = group === 'field' ? (mzone ? PLACE.mzone : PLACE.szone) : PLACE[group];
    return [code, place, +mzone, mzone && input.zones ? 1 << input.zones[i] : 0];
  }));
}

function beginSearch(engine, combinations) {
  const { M, defs } = engine;
  const piles = [[...input.deck, ...Array(DUMMY_DECK).fill(0)], input.hand, input.extra, ...opponent];
  const args = piles.flatMap((codes) => [engine.u16(codes), codes.length]);
  const state = engine.alloc(M._se_state_size());
  if (!M._se_init(defs, state, 8000, 0, ...args, 0)) throw new Error('エンジンが盤面を作れなかった');
  M._se_set_random_first(state, 1);
  M._se_set_halt_turn_end(state, 1);
  M._se_run(defs, state);
  for (const [i, answer] of (prefix ?? []).entries()) {
    const ptr = typeof answer === 'number' ? 0 : engine.bytes(answer);
    const ok = ptr ? M._se_respond_bytes(defs, state, ptr, answer.length) : M._se_respond_int(defs, state, answer);
    if (ptr) M._free(ptr);
    if (!ok) throw new Error(`探索を始める局面を作れません: 応答 ${i} を受け付けない`);
  }
  const goal = searchGoal(), rows = engine.u32(goal.flat());
  const run = M._sew_search_begin(defs, state, FLAGS, combinations, 8, 2, 1, SEARCH_MEMORY, 1, rows, goal.length, rows, 0);
  [state, rows, ...args.filter((_, i) => i % 2 === 0)].forEach((ptr) => M._free(ptr));
  if (!run) throw new Error('探索を始められなかった');
  return run;
}

function guide(engine, run, steps) {
  const { M } = engine, ptr = engine.bytes(steps);
  M._sew_search_guide(run, ptr, steps.length);
  M._free(ptr);
}

/** 報告は 1 行目が「名前=値」の並び、2 行目からが「… | 応答の列 | …」。応答は i:<整数> か b:<16 進のバイト列>。 */
function parseReport(text) {
  const [head, ...lines] = text.split('\n');
  const stats = Object.fromEntries(head.split(' ').filter((x) => x.indexOf('=') > 0).map((x) => [x.slice(0, x.indexOf('=')), x.slice(x.indexOf('=') + 1)]));
  const routes = lines.map((line) => line.split(' | ')).filter((parts) => parts.length > 1).map(([, answers]) =>
    (answers.trim() === '-' ? [] : answers.trim().split(/\s+/)).map((answer) => {
      if (/^i:-?[0-9]+$/.test(answer)) return Number(answer.slice(2));
      if (/^b:([0-9a-f]{2})+$/i.test(answer)) return answer.slice(2).match(/../g).map((x) => parseInt(x, 16));
      throw new Error(`探索の報告に未知の応答があります: ${answer.slice(0, 80)}`);
    }));
  return { stats, routes };
}

function continueSearch({ M }, run, seconds) {
  const size = M._sew_search_continue(run, seconds, 0);
  if (!isCount(size, MAX_REPORT)) throw new Error(`探索の報告の大きさが不正です: ${size}`);
  const ptr = M._malloc(size + 1);
  if (!ptr) throw new Error('WASM のメモリが足りない');
  M._se_search_report(run, ptr, size + 1);
  const text = M.UTF8ToString(ptr);
  M._free(ptr);
  return parseReport(text);
}

const started = performance.now();
const elapsed = () => performance.now() - started;
const left = () => (input.timeout_ms - elapsed()) / 1000;
const out = { status: 'timeout', reason: 'time', proven: false, routes: [], nodes: 0, iterations: 0, plan: 'not_started', passes: [] };
const passes = COMBINATIONS.map((combinations) => ({ combinations, run: 0, done: false, why: null, nodes: 0, seconds: 0, steps: null }));
const overLimit = () => {
  if (input.max_nodes && out.nodes >= input.max_nodes) return 'max_nodes';
  return input.max_iterations && out.iterations >= input.max_iterations ? 'max_iterations' : null;
};

/** 1 段目に 4 割、残りを 2 段目に使って探す（サイトと同じ）。結論が出たら true。
 *
 * 1 回の呼び出しで同時に成り立ったときの優先順位: 到達（found）＞ 探索の完了（exhausted・全段終了の capped など）＞ ノード数・反復の上限 ＞ 時間。 */
function search(engine, seconds) {
  memoryCap = SEARCH_MEMORY_MB;
  const end = Math.min(elapsed() / 1000 + seconds, input.timeout_ms / 1000);
  const first = elapsed() / 1000 + (passes[1].done ? 1 : 0.4) * seconds;
  for (const [i, pass] of passes.entries()) {
    while (!pass.done) {
      const rest = Math.min(end, i === 0 ? first : end) - elapsed() / 1000;
      if (rest <= 0.01) break;
      pass.run ||= beginSearch(engine, pass.combinations);
      if (pass.steps) { guide(engine, pass.run, pass.steps); pass.steps = null; }
      const before = performance.now();
      const { stats, routes } = continueSearch(engine, pass.run, Math.min(SLICE, rest));
      pass.seconds += (performance.now() - before) / 1000;
      out.iterations += 1;
      pass.nodes = Number(stats.nodes ?? 0);
      out.nodes = passes.reduce((sum, p) => sum + p.nodes, 0);
      if (Number(stats.goal_nodes ?? 0) > 0) {
        out.status = 'found';
        out.reason = null;
        out.routes = [...new Map(routes.filter((r) => r.length <= MAX_RESPONSES).map((r) => [JSON.stringify(r), r])).values()].slice(0, MAX_ROUTES);
        if (!out.routes.length) throw new Error('目標に着いたという報告に、使える手順がありません');
        return true;
      }
      const capped = Number(stats.selections_capped ?? 0) > 0 || Number(stats.places_narrowed ?? 0) > 0;
      const unsupported = Number(stats.unsupported ?? 0) > 0;
      if (stats.stopped === 'complete' && !capped && !unsupported) {
        Object.assign(out, { status: 'not_found', reason: 'exhausted', proven: true });
        return true;
      }
      if (stats.stopped !== 'time') {
        pass.done = true;
        pass.why = unsupported ? 'unsupported' : stats.stopped === 'complete' ? 'capped' : String(stats.stopped);
      }
      if (passes.every((p) => p.done)) return false;
      const limit = overLimit();
      if (limit) { out.reason = limit; return true; }
    }
  }
  return false;
}

/** 目標から逆算した「筋書き」を作る。探索を速くする手掛かりなので、作れなくても探索は続ける。 */
async function makePlan(seconds) {
  const end = elapsed() / 1000 + seconds;
  memoryCap = PLAN_MEMORY_MB;
  try {
    const engine = await Engine.create();
    const { M, defs } = engine;
    if (PLAN_API.some((name) => typeof M[name] !== 'function')) { out.plan = 'unavailable'; return null; }
    const known = (codes) => codes.filter((c) => c !== 0);
    const main = known([...input.hand, ...input.deck]), extra = known(input.extra), hand = known(input.hand), goal = planGoal();
    const deck = M._se_plan_deck_new(defs, engine.u32(main), main.length, engine.u32(extra), extra.length, 0, 0, 0);
    const planner = M._se_planner_new(deck, engine.u32(hand), hand.length, 1);
    M._sew_planner_solve(planner, 1, engine.u32(goal.flat()), goal.length, 1e9, 0, 0, 0);
    const rest = end - elapsed() / 1000;
    const code = rest > 0 ? M._sew_planner_continue(planner, rest) : 5;
    out.plan = { 0: 'found', 5: 'time' }[code] ?? 'none';
    if (code !== 0) return null;
    const size = M._sew_planner_steps(planner, 0, 0), ptr = engine.alloc(size);
    M._sew_planner_steps(planner, ptr, size);
    return M.HEAPU8.slice(ptr, ptr + size);
  } catch (e) {
    out.plan = `failed: ${String(e?.message ?? e).slice(0, 300)}`;
    return null;
  }
}

try {
  const engine = await Engine.create();
  const total = input.timeout_ms / 1000;
  if (prefix) out.plan = 'skipped';
  let finished = search(engine, prefix ? total : total * FIRST_SHARE);
  if (!prefix && !finished && !overLimit() && left() > 0.05) {
    const steps = await makePlan(Math.min(left(), total * PLAN_SHARE));
    if (steps?.length) for (const pass of passes) { pass.steps = steps; pass.done = false; }
    finished = search(engine, left());
  }
  if (!finished && passes.every((p) => p.done)) Object.assign(out, { status: 'not_found', reason: passes[1].why });
} catch (e) {
  Object.assign(out, { status: 'error', reason: null, routes: [], error: String(e?.message ?? e).slice(0, 2000) });
}
out.elapsed_ms = Math.round(elapsed());
out.passes = passes.filter((p) => p.run).map(({ combinations, nodes, seconds, done, why }) => ({ combinations, nodes, seconds: Number(seconds.toFixed(3)), done, why }));
const text = JSON.stringify(out);
if (Buffer.byteLength(text) > MAX_OUTPUT) throw new Error(`出力が大きすぎる（上限 ${MAX_OUTPUT} バイト）`);
process.stdout.write(text);
