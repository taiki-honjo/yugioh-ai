# 候補構築を等条件で比べる

デッキの候補を 2 つ以上並べ、初動率・事故率・手札誘発の枚数（厳密値）と、目標盤面への到達率（標本）を比べるツールの説明。

- ツール: [scripts/board_sim_compare_decks.py](../scripts/board_sim_compare_decks.py)
- テスト: [tests/test_board_sim_compare_decks.py](../tests/test_board_sim_compare_decks.py)（エンジン・bwrap・`cards.cdb` 不要）

## 使い方

```bash
T=scripts/board_sim_compare_decks.py; G="env MEM=3500M CPUS=2 scripts/docker/host_guarded_run.sh python3"; W=experiments/<フォルダ>
# 全初手の厳密な確率。エンジン不要で、数秒以内に終わる
python3 $T exact --config sb-hydra-20270101 --config sb-zeroday-20270101 --garnet 8662794 --out $W/exact.json
python3 $T exact --deck 現行=a.ydk --deck 候補=b.ydk --starter 50251045,96345184,59138498+1259915
# 初手を同じシードで引き、隔離探索で解いて比べる。必ず host_guarded_run.sh から起動する
$G $T sample --config sb-hydra-20270101 --deck 候補=b.ydk --rules sb-hydra-20270101 --count 100 --stage core --offline --out $W/compare
$G $T sample …（同じ引数）… --resume      # 止まった続き
```

| 共通のオプション | 内容 |
|---|---|
| `--config` | [board_sim_collect_decks.py](../scripts/board_sim_collect_decks.py) に登録した構築。ラベルは設定名。登録した枚数表と違えば断る |
| `--deck ラベル=パス` | `.ydk`。指定した順に並ぶ |
| `--rules` | `--deck` の構築に使う設定名（初動の判定・目標盤面・評価手札の除外）。`sample` で `--deck` を使うときは必須 |
| `--starter` | 初動の札。`A,B,C+D` は「A か B の 1 枚初動、C と D の 2 枚初動」（組み合わせは 5 枚まで）。全構築で、設定の判定の代わりに使う |
| `--garnet` | 素引きしたくない札。カンマで並べると「どれか 1 枚以上」 |

| `sample` のオプション | 内容 |
|---|---|
| `--count`・`--seed` | 構築ごとの手数と、配札のシード（既定 1） |
| `--stage` | 目標の段階（何度でも指定できる。既定は最初の段階）。目標盤面が構築によって違えば断る |
| `--exclude` | 追加で除外する手札（[board-sim-collect-failures.md](board-sim-collect-failures.md) と同じ書き方） |
| `--resilience ラベル=JSON` | [board_sim_compare_routes.py](board-sim-compare-routes.md) の `--out`。総合表に並べる。探索の条件には入らないので、後から `--resume` に付けてもよい |
| `--resume`・`--retry-timeouts`・`--retry-errors`・`--timeout`・`--max-nodes`・`--max-iterations`・`--max-questions`・`--engine-version`・`--engine-dir`・`--offline` | [board_sim_search.py](board-sim-search.md) と同じ |

終了コードは、0 が「比較できた」（時間切れ・エラーも結果に含む）、1 が「未処理の問題が残っている」、2 が入力・設定・出力先の誤り、3 が「エンジン・Node.js・`bwrap`・`cards.cdb` が無い」、130 が中断。75 はリソースガードの拒否で、迂回しない。

デッキは、メイン 40〜60 枚、EX 15 枚以下、同名 3 枚まで、エンジンと同じ中身に読める行だけ、を確かめる。

## 厳密な確率（`exact`）

C(枚数, 5) 通りの初手を、整数のまま全部数える（近似や乱数は使わない）。JSON には、確率（`rate`）と通り数（`ways`）の両方を書く。

| 項目 | 意味 |
|---|---|
| `starter`・`no_starter` | 初動率と、初動が無い率（事故率）。定義が無い構築は `null`（表では `-`） |
| `hand_traps` | 初手の誘発の期待枚数（`expected`）、枚数ごとの通り数、1 枚以上・2 枚以上の率。対象は [common.json](../scripts/verify/policy/common.json) の `hand_traps` と無限泡影 |
| `garnet` | NG 札を 1 枚以上引く率（`drawn`）、引いて初動もある率（`with_starter`）、引いたときに初動がある割合（`starter_rate_when_drawn`） |
| `diff` | 構築によって枚数が違うカードだけの一覧 |

`has_starter` は任意の関数なので、どの札を見るかを、手札の代わりの記録役を渡して調べる。見つけた札だけで作れる手札をすべて試し、ほかの札を一度も尋ねないことを確かめてから、残りの札をまとめて数える。手札全体を見る関数なら、まとめずに全種類を区別する。区別する札が 30 種類を超えるときは、メモリを使いすぎるので断る。

## 標本の比較（`sample`）

- **配札**: 手ごとに別のシードを使い、全構築に共通のカードを同じ位置に並べて引く。枚数が同じ構築どうしなら、差し替えた枠を引いた手だけが違う。比べる構築の組を変えると、手札も変わる。
- **評価手札**: 設定の policy に登録されたものを必ず除き、引き直す（`redrawn_evaluation` が回数）。読めない登録があれば始めない。
- **同じ手が二度出たとき**: 別の 1 手として数える（解くのは 1 回）。重複を省くと、出やすい手を少なく数えてしまうため。
- **探索**: `board_sim_search.py` と同じ処理・隔離・SHA-256 の照合を使う。隔離なしでは動かない。

| 項目（`stages.<段階>.<構築>`） | 意味 |
|---|---|
| `reach_rate`・`reach_wilson95` | 到達率と 95% Wilson 信頼区間。分母は `judged`（エラーと対象外を除いた手数）で、時間切れは「届かなかった」に数える |
| `proven_unreachable` | 届かないことを、エンジンの探索で調べ終えた手数（`not_found` の内数） |
| `timeout`・`error`・`out_of_scope` | 時間切れ、失敗、サイトが未対応のカードがある手 |
| `mean_elapsed_ms` | 1 問あたりの平均時間（検証を含む。同じ問題は 1 回だけ数える） |

総合表は、展開率（標本）・事故率・期待誘発（厳密値）・誘発耐性を 1 枚に並べる。重み付きの総合点は作らない。誘発耐性は、渡した JSON の手順 1 本あたりの平均で、意味は [board-sim-compare-routes.md](board-sim-compare-routes.md) と同じ（残り誘発だけは多いほど良く、ほかは少ないほど良い）。測っていない誘発は `-`。構築によってシードか誘発の種類が違う JSON、その構築から引けない初手が入った JSON は断る。

### 探索結果を使い回す条件

次のすべてが同じ問題だけを 1 回で済ませる: メインの中身（`main_multiset_sha256`）、EX の中身（`extra_multiset_sha256`）、手札（`hand_key`）、段階（`stage`）、目標盤面の中身（`goal_sha256`）、エンジンの版（`engine_version`）。

メインか EX が 1 枚でも違えば、同じ手札でも解き直す。`.ydk` の並び順とイラスト違いは区別しない（問題も、そろえて並べ直した中身から作る）。使い回すのは同じ出力フォルダの中だけで、上限・コード・`cards.cdb` は全問で同じになる。

### 出力（`--out`）

| ファイル | 内容 |
|---|---|
| `run.json` | 構築と全手札、評価手札の SHA-256、上限、エンジン・コード・`cards.cdb` の SHA-256。`--resume` は、上限以外が 1 つでも違えば断る |
| `rows.jsonl`・`routes/<id>.json` | [board-sim-search.md](board-sim-search.md) と同じ記録。各行に `cache_key` が付く。1 行ごとに同期し、フォルダを `flock` で守る |
| `summary.json` | 全問に結果が出たときに作る。厳密な確率・差分・到達率・誘発耐性 |

`exact` の `--out` も `sample` の `--out` も、途中のシンボリックリンクと `..` を断り、既にあるものには書かない。同期してから、上書きしない改名で置く。

## 実測（2027-01-01）

`exact` は 2 構築で 0.24 秒。両構築の全初手調査（`experiments/sb-*-20270101/census-*`、658,008 通り）と、初動なし・誘発の枚数ごと・ゼロデイの通り数がすべて一致した。

| 構築 | 初動率 | 事故率 | 期待誘発 | 誘発 1 枚以上 | 2 枚以上 | ゼロデイ素引き | 素引き＋初動 |
|---|---|---|---|---|---|---|---|
| `sb-hydra-20270101` | 91.75% | 8.25% | 1.750 | 90.00% | 58.20% | 0.00% | 0.00% |
| `sb-zeroday-20270101` | 91.75% | 8.25% | 1.625 | 87.73% | 53.06% | 12.50% | 10.78% |

`sample --count 3 --stage core --timeout 15` は、両構築とも 3 手すべてで到達（エラー 0、1 問あたり平均 1.1 秒）。動作確認のための手数で、構築の優劣は言えない。

## 制約

- 到達率は「サイトの目標盤面に、先攻 1 ターン目、妨害なしで届くか」だけを見る。実戦で使える盤面か、撃たれた後に立て直せるかは調べない。
- 時間切れがあると、到達率は下限になる。時間で区切るので、境目の問題は実行ごとに結果が変わり得る。多いときは `--retry-timeouts` で時間を延ばす。
- 構築ごとの信頼区間が重なっていても、差が無いとは限らない（手札を構築どうしで対応させているが、区間はその分を見込んでいない）。
- 到達率は評価手札を除いた配札の値、事故率・期待誘発は全初手の値で、母集団がわずかに違う。
- 誘発耐性は、渡した手順の平均にすぎない。構築によって初手が違う手順を渡すと、その差も混ざる。
