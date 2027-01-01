// 盤面シミュレーターの共有 URL に入っている応答列を、URL に書かれた版のエンジン（WASM）へ順に入れ、
// 各応答の直前の「要求」と直後の盤面を、解釈せずに生のまま JSON で書き出す。意味づけは board_sim_decode.py が行う。
//
//   node board_sim_replay.mjs <エンジンのフォルダ>  < {"deck":[..],"hand":[..],"extra":[..],"route":[..]}
//
// 省略できる "opponent":{"deck":[..],"hand":[..],"extra":[..]} は、相手に持たせるカード（足りない分は不明なカード）。付けたときの route には、
// 相手への問い合わせの応答も順に入れる（board_sim_interrupt_eval.py 用）。このときは、隔離を確かめる BOARD_SIM_HOST_NET_NS が必須。
//
// 呼び出しの手順と構造体の並びは、サイトの search.worker（2026-12-31 版）に合わせている。
import { readFileSync, readlinkSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const BUFFER = 65536;
const LOCATIONS = { deck: 1, hand: 2, mzone: 4, szone: 8, grave: 16, removed: 32, extra: 64 };
const DUMMY_DECK = 20; // 山札が尽きないように、サイトがデッキへ足す「不明なカード」の枚数

const MAX_RESPONSES = 1000; // 公開サンプルの最大は 124（board_sim_decode.py と同じ）
const MAX_OUTPUT = 15 * 1024 * 1024; // 盤面などの合計。board_sim_decode.py の stdout の上限 16 MiB に、JSON の記号の分を残す

const hostNetNs = process.env.BOARD_SIM_HOST_NET_NS;
const isNetNs = (v) => /^net:\[[0-9]+\]$/.test(v);
if (hostNetNs !== undefined) {
  const currentNetNs = readlinkSync('/proc/self/ns/net');
  if (!isNetNs(hostNetNs) || !isNetNs(currentNetNs) || currentNetNs === hostNetNs) {
    throw new Error(`ネットワーク名前空間の隔離を確認できません (${currentNetNs}、ホスト ${hostNetNs})`);
  }
}

const dir = resolve(process.argv[2]);
const input = JSON.parse(readFileSync(0, 'utf8'));
// 隔離なしで動かせるのは（board_sim_decode.py の --allow-unisolated-replay）、妨害の無い普通の再生だけ
if (hostNetNs === undefined && (input.opponent !== undefined || input.prefix !== undefined)) {
  throw new Error('ネットワーク名前空間の隔離を確認できません（妨害ありの再生には BOARD_SIM_HOST_NET_NS が必須です）');
}
if (!Array.isArray(input.route) || input.route.length > MAX_RESPONSES) throw new Error(`応答が多すぎる（上限 ${MAX_RESPONSES}）`);
const { default: createEngine } = await import(pathToFileURL(`${dir}/search_engine.mjs`).href);
const M = await createEngine({ wasmBinary: readFileSync(`${dir}/search_engine.wasm`), print: () => {}, printErr: console.error });
const view = () => new DataView(M.HEAPU8.buffer);
let written = 0;
const spend = (size) => {
  if (!Number.isInteger(size) || size < 0) throw new Error(`不正な出力サイズです: ${size}`);
  written += size;
  if (written > MAX_OUTPUT) throw new Error(`盤面の出力が大きすぎる（上限 ${MAX_OUTPUT} バイト）`);
};
const hex = (ptr, size) => {
  if (!Number.isInteger(size) || size < 0 || size > BUFFER) throw new Error(`エンジンの出力サイズが不正です: ${size}`);
  spend(size * 2);
  return Buffer.from(M.HEAPU8.slice(ptr, ptr + size)).toString('hex');
};

const defsFile = readFileSync(`${dir}/defs.bin`);
const defsPtr = M._malloc(defsFile.length);
M.HEAPU8.set(defsFile, defsPtr);
const message = M._malloc(512);
const defs = M._se_defs_load(defsPtr, defsFile.length, message, 512);
if (!defs) throw new Error(`defs.bin を読めない: ${M.UTF8ToString(message)}`);

const buffer = M._malloc(BUFFER);
const opponent = [['deck', 55], ['hand', 5], ['extra', 15]].map(([name, size]) => {
  const codes = input.opponent?.[name] ?? [];
  if (!Array.isArray(codes) || codes.length > size) throw new Error(`相手の ${name} が不正です`);
  return [...codes, ...Array(size - codes.length).fill(0)];
});
const piles = [[...input.deck, ...Array(DUMMY_DECK).fill(0)], input.hand, input.extra, ...opponent]
  .flatMap((codes) => {
    const ptr = M._malloc(Math.max(2, codes.length * 2));
    codes.forEach((code, i) => {
      const index = M._se_defs_find(defs, code);
      if (index < 0) throw new Error(`エンジンの定義に無いカード: ${code}`);
      view().setUint16(ptr + i * 2, index, true);
    });
    return [ptr, codes.length];
  });
const state = M._malloc(M._se_state_size());
if (!M._se_init(defs, state, 8000, 0, ...piles, 0)) throw new Error('エンジンが盤面を作れなかった');
M._se_set_random_first(state, 1);
M._se_set_halt_turn_end(state, 1);
M._se_run(defs, state);

const query = (player, location) => {
  const size = M._se_query(defs, state, player, location, buffer, BUFFER);
  if (size < 0) throw new Error('盤面を読めなかった');
  return hex(buffer, size);
};
const board = () => [0, 1].map((player) => Object.fromEntries(Object.entries(LOCATIONS).map(([name, bit]) => [name, query(player, bit)])));
const prompt = () => {
  const size = M._se_prompt(defs, state, buffer, BUFFER);
  if (size < 0) throw new Error(`問い合わせサイズが不正です: ${size}`);
  return size ? hex(buffer, size) : null;
};
const respond = (answer) => {
  if (typeof answer === 'number') return M._se_respond_int(defs, state, answer) !== 0;
  const ptr = M._malloc(Math.max(1, answer.length));
  M.HEAPU8.set(answer, ptr);
  const ok = M._se_respond_bytes(defs, state, ptr, answer.length) !== 0;
  M._free(ptr);
  return ok;
};
// 直前の応答で使われた効果: [効果を持つカード, 効果番号（①=1…、Ｐ効果は +16）, 使ったカード]
const recordsEffects = !!M._se_used_effects_record;
M._se_used_effects_record?.(1);
const usedEffects = () => {
  const raw = M._se_used_effects?.(buffer, BUFFER / 16) ?? 0;
  if (!Number.isInteger(raw) || raw < 0) throw new Error(`効果記録の件数が不正です: ${raw}`);
  const count = Math.min(raw, BUFFER / 16);
  spend(count * 36); // [u32, u32, u32] を十進で書いたときの最大
  return Array.from({ length: count }, (_, i) => [0, 4, 8].map((offset) => view().getUint32(buffer + i * 16 + offset, true)));
};

const out = { records_effects: recordsEffects, initial: board(), steps: [], next_prompt: null };
for (const answer of input.route) {
  const before = prompt();
  const accepted = before !== null && respond(answer);
  out.steps.push({ prompt: before, accepted, effects: accepted ? usedEffects() : [], board: accepted ? board() : null });
  if (!accepted) break;
}
out.next_prompt = prompt();
process.stdout.write(JSON.stringify(out));
