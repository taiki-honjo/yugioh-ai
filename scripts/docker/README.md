# コンテナの起動スクリプト（共通版）

2026-12-16 のリファクタリング（ユーザー「1,2のリファクタリングを行なって欲しい」の 1）で作った。
これまでは実験フォルダを作るたびに `code/docker.sh`（学習用）と `code/arena_docker.sh`（台本用）を丸ごと写し、
書き込み先・コンテナ名の頭・デッキフォルダだけを書き換えていた。今の環境の写しは、この 2 本を呼ぶだけの入口にした。

| スクリプト | 用途 | 中身の元 |
|---|---|---|
| `train_container.sh` | 学習・評価・手本の書き出しと検査（学習エンジン = 種族宣言対応の学習用ネイティブ `announce-race-native-20261211/train`） | `four-deck-rl-20261129/code/docker-sb.sh` の系統 |
| `host_guarded_run.sh` | コンテナを使わないホスト上の重い処理（上限付き。2026-12-24） | 新規 |
| `resource_guard.py` | 上の 3 本と下の独自ランチャー 8 本が起動直前に呼ぶ共通リソースガード（2026-12-24） | 新規 |
| `mem_trace.py` | 実行中のコンテナのメモリの推移を JSONL に残す（2026-12-25。読むだけ） | 新規 |
| `probe_container.sh` | 初動の台本（`probe.py`・`probe_ht.py` など。アリーナと同じエンジン = `announce-race-native-20261211/arena`） | `elfnotes-rl-20261114/code/arena_docker.sh` の系統 |

## 使い方

新しい実験では、写さずに直接呼ぶ。

```bash
# 学習（GPU）
WORK=experiments/<新しいフォルダ> PREFIX=<名前の頭> GPU=1 CPUS=28 MEM=26G NAME=run1 \
  scripts/docker/train_container.sh <script.py> <引数...>
# 台本（CPU）
WORK=experiments/<新しいフォルダ> PREFIX=<名前の頭> NAME=probe1 CPUS=3 MEM=3500M \
  scripts/docker/probe_container.sh /絶対パス/probe.py <引数...>
```

| 変数 | train_container.sh | probe_container.sh |
|---|---|---|
| `WORK`（必須） | 書き込めるフォルダ（リポジトリ内）。`/tmp` = `WORK/tmp`、作業ディレクトリ = `WORK` | 書き込めるフォルダ。`/tmp` = `WORK/tmp-arena`、作業ディレクトリ = リポジトリの最上位 |
| `ENGINE_DECKS` | エンジンが名前で読むデッキフォルダ。既定 `assets/deck/engine-decks-20261215` | 同じ |
| `PREFIX`・`NAME` | コンテナ名 `<PREFIX>-<NAME>`（既定 `elf-job`） | コンテナ名 `<PREFIX>-<NAME>`（既定 `elf-arena-<番号>`。`PREFIX=` で頭なし） |
| `GPU=1` | GPU を使う（既定 CPU） | （CPU のみ） |
| `CPUS`・`MEM` | 既定 4・14G | 既定 3・6G |
| `DETACH=1` | `docker run -d` | （なし） |
| `PASS_ENV` | 設定されていればコンテナへ渡す変数名。既定 `BENCH_WINDOWS BENCH_IMIT ELF_DECKS_DIR` | 既定 `ELF_DECKS_DIR` |
| `DRYRUN=1` | 起動せず docker の引数を 1 行に 1 つずつ表示 | 同じ |

既定のデッキ `engine-decks-20261215` は、エルフェンノーツだけ新リスト（−1 キラーチューン・プレイリスト、+1 幽鬼うさぎ）。
ほかのデッキは `sacred-beasts-ai-20261212/engine-decks` と同じ。

## 別の worktree から使う（2026-12-27）

`git worktree` で切った作業ツリーでも、その中の `scripts/docker/*.sh`・`duel_arena/run_arena.sh` をそのまま呼べる。

- コード・`WORK` の範囲・`resource_guard.py`・`gate.py` は、呼んだスクリプトのある worktree のもの。`WORK` はその worktree の中に置く。
- 実際にコンテナを起動する worktree は `/tmp` の下に作らない（コンテナの `/tmp` は `WORK` の中に差し替わる）。
- 未追跡の資産（ネイティブ・ランタイム・カード拡張など）は、worktree にあればそれを、なければ共有資産ルートのものを使う。共有資産ルートは
  環境変数 `YGO_ASSET_ROOT`、既定はメイン作業ツリー。どちらにもなければ終了コード 2。
- 学習・台本: 共有資産ルートを同じ絶対パスに読み取り専用で載せる。**メイン作業ツリーの絶対パスを直接書いたスクリプト（`elf_train.py` など）は、
  worktree ではなくメイン作業ツリーのコードを読む。**
- アリーナ: 資産が 1 つでも足りなければ、共有資産ルートの `experiments/`・`references/` を丸ごと重ねる（worktree 側の `experiments/` の変更は見えない）。
  `PORT=8799 duel_arena/run_arena.sh` のように、使用中でないポートを選ぶ。対局の記録は worktree の `duel_arena/training-games/` に残る。
- `GPU=1` の学習は、メイン作業ツリーから始める。`gate.py`・`verify.py` は worktree の中の手本・エンジンだけを見るので、未追跡の資産がない
  worktree では検査証を作れず、終了コード 78 で止まる。

## 共通リソースガード（2026-12-24）

複数のスレッドが同時に重い処理を始めても、ホストのメモリを使い切らないための起動チェック。`train_container.sh`・`probe_container.sh`・
`host_guarded_run.sh` が起動の直前に `resource_guard.py check` を呼ぶ。`DRYRUN=1` の出力は変わらず、チェックもしない。
拒否すると終了コード 75 で終わり、理由と内訳を標準エラーに出す。docker の状態を確認できないときも拒否する。

`train_container.sh` はその前に、学習する設定なのに有効な検査証がなければ終了コード 78 で止める（2026-12-25）。[scripts/verify/README.md](../verify/README.md) を参照。

```bash
python3 scripts/docker/resource_guard.py status            # いまの内訳（--json、--record で観測ログにも残す）
python3 scripts/docker/resource_guard.py history -n 30     # 起動チェックごとの記録（ジョブとエージェントのどちらが増えたか）
# ホスト上の重い処理（前面。環境変数と終了コードはそのまま）
NAME=census MEM=3500M CPUS=4 scripts/docker/host_guarded_run.sh python3 -B heavy.py
# 長時間ジョブ（裏で動かす。環境変数は PATH と PASS_ENV の分だけ渡る。ユニット名を表示する）
NAME=census MEM=3500M CPUS=4 DETACH=1 PASS_ENV="OMP_NUM_THREADS" scripts/docker/host_guarded_run.sh python3 -B heavy.py
```

### 判定

| 条件 | 既定値（環境変数） |
|---|---|
| `MemAvailable − Σ max(0, 上限 − 使用量) − 起動中の予約 − 新規要求` が最低空き以上 | 4096 MiB（`YGO_GUARD_MIN_FREE_MIB`） |
| `Σ 上限 + 起動中の予約 + 新規要求` が `MemTotal − 最低空き − max(実測の常駐消費, 下限)` 以下 | 常駐の下限 3072 MiB（`YGO_GUARD_RESIDENT_FLOOR_MIB`） |
| GPU ジョブは同時に 1 件 | — |
| GPU ジョブと並行する CPU ジョブの合計。先に CPU ジョブがある状態で GPU を始めるときも同じ | 3500 MiB・4 CPU（`YGO_GUARD_GPU_SIDE_MEM_MIB`・`YGO_GUARD_GPU_SIDE_CPUS`） |

- 上の値と `YGO_GUARD_TTL_SEC`・`YGO_GUARD_UNLIMITED_ASSUME_MIB` は、既定より厳しくする指定だけを受け付ける。緩い値と、`YGO_GUARD_MEMINFO` などの
  テスト用の差し込みは、テスト（`YGO_GUARD_STATE_DIR` に専用の場所を指定したとき）以外では拒否する（終了コード 75）。
- 使用量はファイルキャッシュを除いた cgroup の値。`MemAvailable` に反映済みなので、これから増え得る分だけを引く。
- 使用量と `MemAvailable` は同時に読めないので、前後で測って小さい方を使う。256 MiB より動いたら測り直す（4 回まで）。
- 数えるジョブ: 下の常駐以外のすべての稼働中コンテナ、
  `systemd --user` のうちメモリ上限付きのユニットと `ygo-work.slice` の中のユニット。
- 常駐消費として数えるのは、アリーナ（`ygo-duel-arena-<ポート番号>`）、compose の `rag-langfuse-*`・`rag_project-*`、エージェントだけ。
  常駐サービスを新しく足すときは `resource_guard.py` の `SERVICE_PREFIXES` に加える。`--memory` のないほかのコンテナは 14336 MiB まで増えるとみなす。
- GPU ジョブ: `/dev/kfd`・`/dev/dri`・`/dev/nvidia*` か `--gpus`（`DeviceRequests`）か `--privileged` のコンテナ、`GPU=1` の予約、`GPU=1` のホストユニット
  （`ygogpuwork-*`）。`NAME` に gpu が入っていても関係ない。
- 同じ名前のコンテナ・ユニット・予約が既にあれば拒否する。
- `docker inspect` が失敗するか、`docker ps` のコンテナが 1 つでも欠けたら、`docker ps` からやり直す。3 回でそろわなければ拒否する。
- ホストのジョブの CPU は、`CPUQuota` の整数 % に切り上げた値で判定する（`CPUS=0.004` は 0.01）。
- チェックから起動が終わるまでは予約で数える。起動元が生きている間は時間では消えず、次のどれかで消える。
  - 予約より後に作られた、同じ名前・同じ上限のコンテナ（ホストは同じ名前のユニット）が見えた。
  - `DETACH=1`: 起動コマンドが成功または失敗で戻った（ラッパーが `release` を呼ぶ）。`release` なしで起動元が消えたら、次のチェックで気づいてから
    60 秒（`YGO_GUARD_TTL_SEC`）は残す。
  - 前面: 起動元（`exec` で docker 自身になる）が終わり、起動処理中（`created`）の同名コンテナもない。`created` が残っていれば同じ 60 秒の猶予。
- ロックと予約は `/run/user/<uid>/ygo-resource-guard/`、観測ログは `~/.local/state/ygo-resource-guard/memory.jsonl`（5 MiB ごとに回し、旧 3 世代）。

### cgroup の配置（2026-12-24 に実機で確認。cgroup v2、Docker は systemd driver）

| 対象 | 配置 |
|---|---|
| Docker コンテナ | `/system.slice/docker-<id>.scope` |
| T3 本体 | `/user.slice/user-1000.slice/user@1000.service/app.slice/t3code.service`（`MemoryMax=infinity`） |
| エージェント | 同 `app.slice/app-t3code.slice/app-t3code-agents.slice/…/t3code-claude-*.scope` |
| `host_guarded_run.sh` | 同 `user@1000.service/ygo.slice/ygo-work.slice/ygowork-<名前>-<PID>.scope`（または `.service`。`GPU=1` は `ygogpuwork-`） |

- `systemd-run --user -p MemoryMax=... docker run ...` の上限は docker コマンドにしか効かず、コンテナには効かない。
  コンテナの上限は `--memory`（`MEM=`）だけで決まる。`host_guarded_run.sh` は `docker` を直接渡すと断る。
- コンテナの長時間ジョブは、これまでどおり `systemd-run --user --unit=...`（MemoryMax なし）から `train_container.sh` を呼ぶ。
- ホストのジョブは T3 と別の cgroup に入るので、上限を超えるとそのジョブだけが終了する（終了コード 137、スワップは使わない）。

### 独自ランチャー（2026-12-25 に接続、8 本）

- `experiments/training-improvement-20261222/cf/` の `run_cf.sh`・`run_p0.sh`・`t1/run_t1.sh`・`t2/run_t2.sh`: `train_container.sh` の `DRYRUN=1` の出力を
  加工して起動する。出力が空なら終了コード 2。
- `curtain-yummy-openings-20261222` の `phases/run.sh`・`train_map40/gen/run_gen.sh`、`yummy-map40b-20261223` の `phases/run.sh`・`train_map40b/gen/run_gen.sh`。

どれも `exec` の直前に `resource_guard.py check ... --pid $$ --foreground </dev/null` を呼ぶ。**呼び出し側では `check` しない**
（同じ名前の二重予約になり、拒否される）。`t1_cycle.py`・`t2_cycle.py`・`launch_p1.sh` は終了コード 75 をガードの拒否として表示する。
接続前の版は `cf/t1/v_guard0/`・`cf/t2/v_guard0/`。

### メモリの記録（`mem_trace.py`）

```bash
python3 -I scripts/docker/mem_trace.py --container <PREFIX>-<NAME> --out <run-dir>/mem_trace.jsonl --wait 600
```

5 秒ごとに `anon + shmem`・`memory.peak`・`memory.events`・`MemAvailable`、60 秒ごとに役割別とプロセス別の RSS を追記し、コンテナが消えたら
まとめを書いて終わる。最後の読み取りから終了まで（最大 5 秒）の変化は残らない。

### 制約

- **ガードを通らない起動がある**: `duel_arena/run_arena.sh` と、下の「入口にしなかった写し」。起動後は数えるが、起動そのものは止めない。
  これ以外の `.sh` がガードなしで `docker run` するか、`DRYRUN=1` の出力を加工して起動すると、`tests/test_launcher_guard.py` が失敗する
  （除外は 1 ファイルずつ理由を書いてある。Python などから直接起動するものは調べない）。
- **`MEM=26G` の学習は通らない**: 実メモリは 31725 MiB。最低空き 4096 MiB と常駐の下限 3072 MiB を引くと、ほかのジョブがなくても 24557 MiB が上限。
  常駐消費が 5 GiB なら約 22 GiB まで。`status` の「いま起動できる上限」を見て `MEM` を決める。
- 判定は起動時だけ。起動後にエージェントや上限のない処理が増えた分は止められない。観測ログも起動チェックの時だけ増える
  （定期的に残すなら `status --record` を timer などで呼ぶ）。
- ホストで直接動く GPU プロセスは、`host_guarded_run.sh` の `GPU=1` で起動したものだけを GPU ジョブとして数える。

テスト: `python3 -B -m unittest tests.test_resource_guard tests.test_launcher_guard tests.test_mem_trace`（偽の docker・meminfo・cgroup を使い、実環境には触らない）。

## 入口にした写し（12 本）

各入口は `WORK`・`PREFIX`・`ENGINE_DECKS`・`PASS_ENV` を決めて共通版を呼ぶだけ。前の全文は `before-refactor-20261216/` にある。

| 写し | 共通版 | PREFIX | ENGINE_DECKS | PASS_ENV |
|---|---|---|---|---|
| `experiments/training-ab-20261214/code/docker.sh` | train | ab1214 | sacred-beasts-ai-20261212/engine-decks | BENCH_* |
| `experiments/training-review-fixes-20261215/code/docker.sh` | train | rf1215 | 同上 | BENCH_* |
| `experiments/training-speedup-20261213/code/docker.sh` | train | speed1213 | 同上 | BENCH_* |
| `experiments/visibility-audit-20261214/code/docker.sh` | train | visaudit | 同上 | BENCH_* |
| `experiments/elfnotes-unified-sft-20261216/code/docker.sh` | train | us1216 | assets/deck/engine-decks-20261215 | BENCH_* |
| `experiments/four-deck-rl-20261129/code/docker-sb.sh` | train | fourdeck1129 | sacred-beasts-ai-20261212/engine-decks | なし |
| `experiments/auto-demo-20261215/code/docker.sh` | train | ad1215 | `ELF_DECKS_DIR`、なければ sacred-beasts-ai-20261212/engine-decks | BENCH_*・ELF_DECKS_DIR |
| `experiments/artmage-ai-20261128/code/docker-sb.sh` | train | artmage1128 | sacred-beasts-ai-20261212/engine-decks | なし |
| `experiments/sacred-beasts-ai-20261212/code/docker.sh` | train | sb1212 | 同上（このフォルダの engine-decks） | なし |
| `experiments/elfnotes-rl-20261114/code/arena_docker.sh` | probe | （なし。名前の既定 elfnotes-arena-<番号>） | assets/deck/engine-decks-20261208 | なし |
| `experiments/training-ab-20261214/code/arena_docker.sh` | probe | ab1214 | assets/deck/engine-decks-20261208 | なし |
| `experiments/auto-demo-20261215/code/arena_docker.sh` | probe | ad1215 | `ELF_DECKS_DIR`、なければ assets/deck/engine-decks-20261208 | ELF_DECKS_DIR |

BENCH_* = `BENCH_WINDOWS BENCH_IMIT`。`PASS_ENV` は前の写しが渡していた組のまま（渡す組が変わると、
呼び出し側で設定した変数がコンテナに届くかどうかが変わるため）。

## 入口にしなかった写し（そのまま凍結）

上の 12 本以外の `experiments/*/code/*docker*.sh`（27 本。`docker-alldecks.sh`・`docker-mixia.sh`・各フォルダの古い `docker.sh`、
`artmage-ai-20261128`・`lddm-ai-20261205`・`skystriker-rules-20261207` の `arena_docker.sh` など）は、
古いネイティブ（種族宣言の前）や古いデッキフォルダを使う昔の環境なので、当時の再現のために触っていない。
`duel_arena/run_arena.sh`（アリーナ本体）も対象外。

## 確かめたこと（2026-12-16）

- docker の引数の一致: 12 本 × 3 通りの設定（既定 / `GPU=1 DETACH=1 NAME CPUS=28 MEM=26G` /
  `NAME CPUS=4 MEM=3500M ELF_DECKS_DIR BENCH_WINDOWS` を設定）で、前の写し（`exec docker run` を表示に置き換えたもの）と
  入口の `DRYRUN=1` の出力を比べ、36/36 が一字一句同じ（プロセス番号入りの既定名だけ `arena-PID` にそろえて比較）。
- 実際の起動: `training-ab-20261214/code/docker.sh` と `elfnotes-rl-20261114/code/arena_docker.sh` で小さなコンテナを起動し、
  作業ディレクトリ・互換パス・ネイティブの sha・デッキフォルダが見えることを確認。
- auto-demo の来歴（`auto-demo-20261215/code/provenance.py` の `replay_env`）: エンジンの固定値（ネイティブの sha・cards.cdb の sha・
  `FIXED_SO`）を `code/docker.sh` から正規表現で読んでいたので、入口に固定値がないときは `train_container.sh` から読むようにした
  （同じ文面の行なので値は同じ。前の provenance.py も `before-refactor-20261216/` に置いた）。digest は変更前と同じ（デッキ指定なし `373bf822…`、`ELF_DECKS_DIR` あり `a19e118f…`、コンテナ内も同じ）。
