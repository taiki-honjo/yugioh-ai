# 失敗する初手を集めて、盤面シミュレーターに解かせる問題にする

自然配札をモデルに 1 ターン目だけ打たせ、目標盤面に届かなかった初手を区分ごとに集めて、[盤面シミュレーター](board-sim-share-format.md) で開ける「手順なし」の URL にするツールの説明。

- ツール: [scripts/board_sim_collect_failures.py](../scripts/board_sim_collect_failures.py)、デッキ別の設定: [scripts/board_sim_collect_decks.py](../scripts/board_sim_collect_decks.py)
- テスト: [tests/test_board_sim_collect_failures.py](../tests/test_board_sim_collect_failures.py)（エンジン・モデル不要）

作るのは問題の URL まで。自動探索は [board-sim-search.md](board-sim-search.md)、見つけた手順の取り込みは [board-sim-to-demo.md](board-sim-to-demo.md)。

## 使い方

```bash
T="$PWD/scripts/board_sim_collect_failures.py"; W=experiments/<フォルダ>; C=sb-hydra-20270101
python3 $T draw --config $C --count 200 --seed 1 --out $W/draw.json                     # 1. 配札（ホスト）
WORK=$W PREFIX=bsim CPUS=4 MEM=3500M ENGINE_DECKS=<共有資産>/experiments/sb-hydra-20270101/engine-decks \
  scripts/docker/train_container.sh "$T" play "$PWD/$W/draw.json" --out "$PWD/$W/play"  # 2. 打たせる（CPU のコンテナ）
python3 $T classify $W/draw.json $W/play --out $W/classified                            # 3. 区分と集計（ホスト）
python3 $T questions $W/classified --out $W/questions.jsonl                             # 4. URL（ホスト）
```

ホスト側は Python 3.12 の標準ライブラリだけで動く。設定は `sb-hydra-20270101`（ヒドラ型）と `sb-zeroday-20270101`（ゼロデイ型）。`ENGINE_DECKS` は `--config` と同じ構築のフォルダを渡す。

| 終了コード | 意味 |
|---|---|
| 0 | 成功 |
| 1 | `play` が最後まで終わっていない（`--max-episodes` に達した、続けられないエラー）。`--resume` で続ける |
| 2 | 入力・デッキ・設定の誤り。除外する評価手札が読めない場合も含む |
| 3 | エンジン・モデル・カード DB・サイトの台帳が無い |
| 75 | 共通リソースガードの拒否（[scripts/docker/README.md](../scripts/docker/README.md)）。迂回しない |

どの段階も、出力先が既にあれば上書きせずに止まる。出力は隣の一時ファイルに作り、最後まで成功したときだけ名前を変えて公開する。`play` の `rows.jsonl` だけは、1 局ごとに追記する。

## 4 段階の流れ

```
.ydk ＋ 評価手札・学習済み手札 ─ draw → draw.json ─ play → run.json・rows.jsonl ─ classify → summary.json・hands.jsonl・failures.jsonl ─ questions → questions.jsonl
```

### 1. draw

- `.ydk` がメイン 40 枚・EX 15 枚で、設定の枚数表（`main_recipe`・`extra_recipe`）と同じことを確かめる。
- `.ydk` は、エンジンの読み方（数字だけの行がカード）でも同じ中身になるものだけを通す。カードの行の前後の空白、空行、CRLF などで食い違えば止まる。
- シード固定で 5 枚ずつ引く。手札は、イラスト違いをそろえた番号を枚数分並べたキーで区別する（同名 1 枚と 2 枚は別の手札）。既に出た手札は飛ばす。
- 評価用の手札は、**打たせる前に**除く。対象は `scripts/verify/policy/<デッキ>.json` に登録されたすべての評価セットと、`--exclude`（JSON・JSONL、`ファイル#項目`、`手本フォルダ#区分`、前回の `draw.json#hands`）。`--exclude` の場所は `draw.json` に残り、`play` でも読み直すので、リポジトリか共有資産の中に置く（コンテナから `/tmp` は見えない）。
- 除外元が無い、空、知らない形式、5 枚の配列が複数あって手札を決められない場合は、飛ばさずに終了コード 2。学習入口の変数（`entry_attr`）やシード（`eval_seeds`）のようにホストで読めない登録は、設定の `substitutes` に控えを書く。控えが無い登録も終了コード 2。
- モデルが学習した手札は除かず、`learned` の印を付ける。

### 2. play

- 始める前に、コンテナのエンジンが読む `.ydk` が `draw.json` のデッキと並び順まで同じことを確かめる。違えば 1 局も打たずに止まる。
- 新しく始めるときも `--resume` でも、登録された評価セットと `--exclude` を読み直し、除外した手札の集合が `draw.json` の記録と同じことを確かめる。変わっていれば終了コード 2（draw からやり直す）。
- 1 局ごとに、両席の手札・EX の中身と山札の枚数を固定初手と照合する。山札の中身はエンジンが出さないので、枚数だけを見る。
- 先攻はモデルの最善手（乱数なし）、相手は同じデッキでパスだけ。1 ターン目の終わりの自分の盤面を記録する。
- まず全手札を 1 回ずつ打ち、**目標に届かなかった手札だけ**、山札順を変えて 3 回ずつ打ち足す。エンジンエラーの手札は打ち足さない。
- 局の識別は「手札キー × 山札順の番号」。開始と結果を 1 行ずつ書き、ディスクに書き終えてから次へ進む。`--resume` は結果のある局を飛ばす。draw・モデル・エンジン・方針（`scripts/verify/policy` の SHA-256）が前回と違えば続きにしない。同じ出力への同時書き込みも拒否する。
- 盤面未達ではないものは `error` に分ける: カードスクリプトのエラー、例外、不正な選択、手数の上限、途中で対局が終わった、配札の食い違い、メモリ不足、対局を解放できない。最後の 3 つは、その場で止まる。同じ局でカードスクリプトのエラーも出ていれば、種類は元のエラーのまま、件数を `lua_errors` に添える。
- 結果を残さずに 2 回続けて落ちた局（強制終了・時間切れなど）は `interrupted` として閉じ、3 回目は動かさない。エラーの局をもう一度打つときは `--retry-errors`。

### 3. classify

**サイトの目標**（`site_goals`。カードがそろったか）と**実戦での判定**（`checks`。伏せ・置き場所・空きゾーン・効果の使い残しなど）を別々に調べる。サイトの目標盤面は伏せ・表示形式・空きゾーンを表せないため。三幻魔の実戦での判定は全初手調査と同じ置き場所を求め、超雷龍は EX ゾーン、四花繚乱はメイン 3 に限る。両方を満たし、方針違反も無いものだけが成功。それ以外は、上から順に最初に当てはまる区分になる。

| 区分 | 条件 |
|---|---|
| `engine_error` エンジンエラー | 局が成り立たなかった。率の分母に入れない |
| `policy_violation` 方針違反 | 手札誘発のセット、伏せられる罠・速攻魔法の残し、デッキ別の違反。盤面がそろっていても成功にしない |
| `no_starter` 初動なし | 設定の `has_starter` が偽 |
| `learned_hand` 学習済み手札の失敗 | モデルが学習した手札で届かなかった（`learned_hands_match_model` が `true` のときだけ） |
| `core_unreached` 核未到達 | 最初の目標に届かない |
| `full_unreached` 核到達・フル未到達 | 核はそろったが、フルか実戦での判定が足りない |

- 手札の区分は初回の結果で決める。集計は初回（`first_pass`）と打ち足し（`extra_orders`）に分け、分母を混ぜない。打ち足しは失敗した手札だけなので、その率を全体の成功率として読まない。
- `summary.json` には、デッキ系統、メイン・EX の中身と SHA-256、モデル・エンジン・カード DB・語彙の SHA-256、評価集合の SHA-256 と出所、シード、除外数も残す。
- `play` が途中なら止まる。途中の集計は `--allow-partial`（`complete` が `false` になる）。
- `learned` の印は設定の既定モデルのもの。`--model` で別のモデルを打たせると `learned_hands_match_model` が `false` になり、`learned_hand` の区分は使わず通常の未到達に入れる。

### 4. questions

- 失敗した手札ごとに、設定の目標をやさしい順に 1 問ずつ作る。三幻魔は、核（超雷龍＋合殺＋ウリア）→ 核＋四花繚乱 → フル（さらに墓地にファイアウォールとハイドライブ）。
- モデルが届いた段階も作り、`reached_by_model` で示す。エンジンエラーの手札は除く。
- `classified` の代わりに `draw.json` を渡すと、打たせる前の全手札から作る。
- 番号 `0` か、サイトの台帳（`cards.json`）で未対応のカードが初手・目標にあれば `status` を `out_of_scope` とし、理由を書いて URL を作らない。山札や EX だけにある未対応カードは `unknown_deck_cards` で知らせる。
- 台帳はエンジンの版ごとにサイトから取得して照合する（`--offline` で取得を禁止、`--engine-version` で版を指定）。

## デッキを足す

`board_sim_collect_decks.py` に `DeckConfig` を 1 つ足して `CONFIGS` に入れる。目標、盤面判定、初動の条件、枚数表、控え、学習済み手札、モデルはすべてここに書き、収集の本体にはデッキ固有の条件を書かない。`scripts/verify/policy/<デッキ>.json` も要る。今あるのは三幻魔の 2 構築だけで、ほかのデッキでは動かしていない。

## 制約

- 三幻魔の既定モデル `s0110` は、2027-01-01 より前の構築で学習した未採用のモデル。新しい構築での成績は、今の構築を学習したモデルの成績ではない。
- 実戦での判定は 1 ターン目の終わりの盤面だけを見る。相手ターンの融合や四花繚乱の効果を、実際に動かして確かめるわけではない。
- 相手は妨害しない。
- 「初動なし」は設定の条件による。妥協した初動は数えないので、届く手順が無いという意味ではない。
- サイトの探索で手順が見つからないことも、届かないことの証明にはならない。URL のデッキは `.ydk` の並び順で、`play` の山札順とは違う。
