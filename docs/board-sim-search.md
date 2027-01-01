# 盤面シミュレーターの問題を、手元で自動探索する

「手順なし」の URL を、[盤面シミュレーター](board-sim-share-format.md) のエンジンを手元で隔離して動かして解き、手順入りの URL にするツールの説明。サイトの画面やサーバーは使わない。

- ツール: [scripts/board_sim_search.py](../scripts/board_sim_search.py)、隔離の中で動く探索: [scripts/board_sim_search.mjs](../scripts/board_sim_search.mjs)
- テスト: [tests/test_board_sim_search.py](../tests/test_board_sim_search.py)（エンジン・Node.js・bwrap 不要）

## 使い方

**必ず [host_guarded_run.sh](../scripts/docker/host_guarded_run.sh) から起動する。** 終了コード 75（リソースガードの拒否）は迂回しない。

```bash
G="env MEM=3500M CPUS=2 scripts/docker/host_guarded_run.sh python3"; W=experiments/<フォルダ>
$G scripts/board_sim_search.py '<URL か d= の文字列>' --offline                                    # 1 問。結果を標準出力へ
$G scripts/board_sim_search.py $W/questions.jsonl --out $W/search --stage core --offline           # まとめて
$G scripts/board_sim_search.py $W/questions.jsonl --out $W/search --stage core --offline --resume  # 止まった続き
```

Node.js 22.13 以降と `bwrap` が必要。長いバッチは `DETACH=1` を付けて裏で動かす（[scripts/docker/README.md](../scripts/docker/README.md)）。

| オプション | 内容 |
|---|---|
| `--timeout` | 1 問あたりの探索の秒数（既定 60）。起動と検証の時間は別 |
| `--max-nodes`・`--max-iterations` | ノード数と、0.5 秒ごとの反復回数の上限（既定なし）。区切りごとに見るので、少し超えてから止まる |
| `--stage` | その段階だけを解く（三幻魔は `core`・`core-four`・`full`。何度でも指定できる） |
| `--max-questions` | 今回探索する数。残れば終了コード 1 |
| `--resume` | 続きから。入力・段階・上限・エンジン・探索コードのどれかが前回と違えば断る |
| `--retry-timeouts`・`--retry-errors` | 時間切れ・エラーを解き直す（`--resume` と一緒に使う）。上限を変えられるのは `--retry-timeouts` のときだけ |
| `--engine-version` | 探索に使う版（既定は URL の版。問題によって違えば指定が要る）。見つけた URL もこの版になる |
| `--engine-dir`・`--offline`・`--allow-unverified-engine`・`--cdb` | `board_sim_decode.py` と同じ |

| 終了コード | 意味 |
|---|---|
| 0 | 全問に結果がある（時間切れ・エラーも結果に含む）。URL 1 件なら、手順が見つかった |
| 1 | 未処理の問題が残っている。URL 1 件なら、見つからなかった |
| 2 | 入力・設定の誤り、既にある出力先、前回と違う条件での `--resume` |
| 3 | エンジン・Node.js・`bwrap` が無い、SHA-256 の不一致 |
| 130 | 中断（Ctrl+C・SIGTERM）。`--resume` で続ける |

## 失敗の収集から手本まで

```bash
# 1. 失敗した初手を問題にする（docs/board-sim-collect-failures.md）
python3 scripts/board_sim_collect_failures.py questions $W/classified --out $W/questions.jsonl --offline
# 2. 解く
$G scripts/board_sim_search.py $W/questions.jsonl --out $W/search --offline
# 3. 見つかった手順を手本にする（docs/board-sim-to-demo.md）。routes/<id>.json は board_sim_decode.py --json の出力と同じ
python3 scripts/board_sim_to_demo.py check $W/search/routes/<id>.json --deck <学習用デッキ>
WORK=$W PREFIX=bsim CPUS=2 MEM=3500M scripts/docker/probe_container.sh "$PWD/scripts/board_sim_to_demo.py" play $W/search/routes/<id>.json --deck <学習用デッキ> --out $W/line.json
```

学習用デッキは、問題を作ったデッキと同じ構築にする。

## 出力（`--out`）

| ファイル | 内容 |
|---|---|
| `run.json` | 入力の SHA-256、段階、上限、エンジンの版と 4 ファイルの SHA-256、探索・再生スクリプトの SHA-256 |
| `rows.jsonl` | 1 問ごとの `start` と `result`。書いてディスクに同期してから次へ進む。最後の `result` が今の結果 |
| `routes/<id>.json` | 見つけた手順（`board-sim-decode/1`） |
| `found.jsonl` | 見つけた問題の `id`・`url`（`?d=...#result`）・`route_json` など。全問に結果が出たときに作る |
| `summary.json` | 全体と段階ごとの件数、状態ごとの `id`。全問に結果が出たときに作る |

既にある出力先には書かない。同じ出力への同時書き込みも断る。

| `status` | 意味 |
|---|---|
| `found` | 手順が見つかり、URL を読み直して再生し、目標に届くことを確かめた |
| `not_found` | 探索が終わったが見つからない。`proven` が `true`（`reason` は `exhausted`）なら、エンジンの探索では全通りを調べ終えた。`capped`（組み合わせを省いた）、`unsupported`（エンジンが扱えない処理）、`exhausted_without_unknown`（山札に未対応のカードがある）などは、届かないことの証明ではない |
| `timeout` | 上限に達した（`time`・`max_nodes`・`max_iterations`、プロセスごと止めたら `hard_timeout`） |
| `error` | エンジンの失敗、見つけた手順が検証に通らない、など。`reason` が `interrupted` なら、結果を残さずに 2 回続けて落ちた（メモリ不足など）ので止めた |
| `out_of_scope` | 探索していない。問題が対象外か、初手・目標にサイトが未対応のカードがある |

## 探し方

サイトの `search.worker`（2026-12-31 版）と同じ関数・フラグ・メモリ上限を使う。違うのは並べ方だけで、サイトは探索と「筋書き作り」（目標からの逆算）を同時に動かすが、ここでは 1 スレッドで順に動かす。

1. 探索（時間の 25%）。組み合わせを絞った段に 4 割、広げた段に 6 割
2. 筋書き作り（35% まで）。準備だけで、デッキにより 2〜9 秒かかる
3. 残り時間で、筋書きを手掛かりに 1 の続きを探す。筋書きが作れなくても続ける

ノード数と結果は、時間で区切るので実行ごとに変わる。

## 安全のための決まり

[board_sim_decode.py](board-sim-share-format.md#取得したコードの扱い) の仕組みを共用し、探索には隔離を外す指定を設けていない。

- **通信の遮断**: `bwrap --unshare-all` が必須。無ければ始めない。ネットワーク名前空間が分かれたことを、起動前と、探索スクリプトの中（`BOARD_SIM_HOST_NET_NS`）の両方で確かめる。
- **エンジン**: 登録済みの SHA-256 と毎回照合し、照合したバイト列を `0700` の一時フォルダに複写して渡す。未登録・改ざんされたエンジンは動かさない。途中で照合に合わなくなれば、そこで止まる（問題の失敗には数えない）。
- **権限**: Node の `--permission` で、読めるのはエンジンの複写とスクリプトだけ。書き込みと子プロセスは禁止。
- **上限**: 時間（自分で止まらなければ 60 秒の猶予の後にプロセスごと止める）、出力 1 MiB、WASM のメモリ（探索 1,400 MiB、筋書き 1,024 MiB）。
- エンジンのバイナリ（`search_engine.*`・`defs.bin`・`cards.json`）は、コミットも再配布もしない。

## 制約

- 探索の条件は再生と同じ: 先攻 1 ターン目、相手は何もしない、ドローしたカードは「不明なカード」。
- 手順は目標に届いたところで終わる。罠の伏せ方や余りカードの扱いなど、手本としての良し悪しは見ない（`board_sim_to_demo.py` の規則と人の確認が要る）。
