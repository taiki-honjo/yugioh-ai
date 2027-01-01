# 学習前の手本の検査（verify）

手本と評価セットを、学習を始める前に機械で確かめる。設計は [docs/guard-and-verify-design-2026-12-25.md](../../docs/guard-and-verify-design-2026-12-25.md)。
合格すると `<run-dir>/verify.json`（検査証）ができ、`train_container.sh` が GPU 学習の直前に照合する。**有効な検査証がない学習は、終了コード 78 で始まらない**。

| 項目 | 内容 |
|---:|---|
| 1 | 評価用の手札（`heldout`）と、評価対局のシードが学習側に混ざっていない |
| 2 | 手札誘発をモンスターとしてセットする手を教えていない（全ターン、`loss > 0` の手だけ） |
| 3 | 先攻 1 ターン目に End を選んだ時点で、エンジンが罠・速攻魔法の Set を提示していない |
| 4 | 今のエンジンで再生すると、観測・選択肢・最終盤面が手本の記録とバイト単位で一致する |

## 使い方

```bash
# 学習設定 1 件（項目 1〜4）。学習を始めるにはこれが要る。WORK は <run-dir> を含むフォルダ、ENGINE_DECKS は学習と同じ値にする
WORK=<実験フォルダ> ENGINE_DECKS=<学習と同じ> NAME=verify CPUS=4 MEM=<必要量> scripts/docker/train_container.sh \
  "$PWD/scripts/verify/verify.py" run <run-dir> --entry <train.py> [--jobs 2] [--replay-from <json>] [--only 1,2,3] [--report-only]
# 手本フォルダだけ（項目 2〜4）。結果は WORK の中に書く。学習を始める検査証にはならないが、run の --replay-from に使える
WORK=<実験フォルダ> ENGINE_DECKS=<学習と同じ> NAME=verify CPUS=4 MEM=3500M scripts/docker/train_container.sh \
  "$PWD/scripts/verify/verify.py" demos "$PWD/<手本フォルダ>" --deck Map40B --jobs 3 --out "$PWD/<実験フォルダ>/<結果.json>"
# 項目 2・3 だけなら標準ライブラリだけで動くので、ホストでもよい
python3 -B scripts/verify/verify.py demos <手本フォルダ> --deck Map40B --only 2,3 --report-only --out <結果.json>
# 検査証の照合だけ（学習は始まらない）
ENGINE_DECKS=<学習と同じ> python3 -I scripts/verify/gate.py --work <WORK> --gpu 1 -- <train.py> <run-dir>
# 例外ファイルだけ
python3 -I scripts/verify/policy_loader.py [<デッキ> ...]
```

| 出力 | 場所 |
|---|---|
| `run` | `<run-dir>/verify.json` |
| `demos` | `verification/demo-sets/<digest>.json`。`--out` で変更できる（コンテナから書けるのは `WORK` の中だけ） |
| `--report-only` | 検査証は作らない。`--out` を付けたときだけ、`"report_only": true` の結果を書く |

- `run` は `--entry` がなくても動くが、学習器が実際に読む列と照合できないので、合格にはならない（1 か 3）。
- 列と手本は 1 対 1 で照合する（ケース名・sha256・`repeat` を反映した本数）。余分な列、足りない列、出どころの分からない列は 1。
- `--entry` は入口を読み込んで `T.load_demos()` を呼ぶ。`T.main()` とログの書き込みは止めるので、学習は始まらない。
  全列をメモリに載せる（Map40B の基本手本だけで配列が約 2.6 GiB）。`MEM` はその分を見込む。
  実測（Map40B の 3,842 本、`--jobs 1`）：読み込みで最大 2,977 MiB、再生中は約 600 MiB、全体で約 8 分半。`MEM=3500M` で足りる。
- `--only` で項目を減らした結果は、全部合格でも `"complete": false` になり、学習は始められない。
- `--jobs N` は項目 4 の並列数。1 つにつき約 700 MiB を使う（列の読み込みとは重ならない）。
- `--replay-from` は、以前の結果で項目 4 に合格した手本の再生を省く。検査コード・エンジン・デッキ・再生関数・観測を作るコードと、手本の sha256 が同じものだけ。
  以前の版（`schema` 2 以下）の結果は使えない（2）。

## 項目 4（再生）

`record.json` の形式で方法が決まる。記録と違えば、その手の番号（0 始まり）を出して不合格にする。似た選択肢への読み替えはしない。

| 形式 | 再生 |
|---|---|
| `fixture`・`make`・`hist`・`mine`・`board` がある（Map40・Map40B） | 両席の選択番号をそのまま使う |
| `fixture`・`make`・`board` と、自分の手の独立記録（`mine` か 11 列の `trace`）がある | 自分は独立記録の番号、相手は `opponent_steps` を順番どおり。なければパス |
| `fixture` 形式で、自分の手の独立記録がない | 検査できない（3）。`labels` は検査対象なので、それで再生しても誤りに気づけない |
| `seat` が 1（学習側が後攻）で `fixture`・`make`・`hist`・`mine`・`end` がある | 両席の選択番号をそのまま使い、自分の手は全ターン分を照合する。終わりは、終局なら `end` の `win`・`done`、続いていれば相手の 3 ターン目の最初のメインフェイズの選択（`turn_count` 3・`to_play` 0・`phase` 4・`select_idlecmd`）で、その時点の `lp`・`olp`（相手）・`turn`・`field`（両者の `[席, 場所, 位置, カード, 表示形式]`）・`hand` がすべて一致すること。続いている手本の `hist` が、この地点の手前で終わるか、越えていれば不合格（盤面を変えない余分な手も含む）。`result` があれば `end` と照合する（`win` は終局して勝ち、`clear` は続いている。ほかの値は 3） |
| `branch`・`search` がある（反実仮想） | 再生しない。`<抽出>/validate_report.json` と `<抽出>/frozen/manifest.json` の合格と sha256 を照合する。manifest に `validate_report_sha256` がなければ 3 |
| 上のどれでもない、手札誘発の手本なのに `opponent_steps` がない | 検査できない（3）。記録し直す |

どの形式でも、独立記録の番号・内容を全手の `labels` と突き合わせる（最後の手も含む）。新しい手本には、自分の手ごとに
`mine`（`[選択番号, 選択肢の内容 8 項目]`。Map40B の書き出しと同じ形）を `record.json` に残す。後から `labels` を写して作ってはいけない。

項目 3 は先攻 1 ターン目だけの検査なので、後攻の手本は対象外になる（2 ターン目の End は調べない）。
項目 3 も調べるときは、End を選ぶ直前の手札と魔法・罠ゾーンの空きからも、伏せられるカードを数える。エンジンの選択肢と食い違えば
`state_differences` に残して注意を出す（合否は選択肢で決める）。

## 起動前の照合 `gate.py`

`train_container.sh` が、リソースガードと docker の前に呼ぶ。`DRYRUN=1` では呼ばない。通ったときも、結果と使った例外を標準エラーに出す。

| 起動 | 結果 |
|---|---|
| 引数に、学習する `config.json` のあるフォルダがない。評価だけの設定（`rl.max_decisions` と `imitation.max_steps` がどちらも 0） | 通す |
| 学習する設定で `GPU=1` 以外 | 1 行表示して通す（検査自体もこの形で動く） |
| `policy/common.json` の `gpu_tools` に登録したスクリプト（学習済みの run を GPU で読むだけの測定） | 通す。登録はユーザーの承認が要る |
| 学習する設定で `GPU=1` | `verify.json` が今の状態と一致すれば通す。違えば 78 |

照合するもの：config の手本・評価に関わる項目、例外ファイルと期限、検査コード、エンジン（ネイティブ・`cards.cdb`・カードスクリプト・語彙）、
エンジンのデッキファイル、対戦相手のデッキ名と各 `.ydk`、`elf_train.py` の再生と手本読み込みの部分、観測を作るコード（`gate.py` の `OBSERVATION`）、
手本・評価セット・学習入口とその隣のコード、反実仮想の報告。手本と評価セットの場所は、起動のたびに config と policy から求め直す。
リンクの張り替えと、自動で見つける索引（`*-index.json` など）の増減も 78 になる。
学習率・対戦相手のモデル・開始モデル・`note` などの変更では、検査し直さなくてよい。相手のデッキの追加・削除・差し替えは検査し直す。知らない config 項目が変わったときは検査し直す（`gate.py` の `UNRELATED`）。

78 は待っても通らない。手本か設定を直して検査し直すか、期限付きの例外を記録する。検査を飛ばす変数や引数はない。
`verify.json` の `seal` は書きかけや手直しに気づくためのもので、署名ではない。

`train_container.sh` を通らない起動でも止まるように、新しい `train.py` は `T.main()` の直前に `gate.require(T.RUN)` を呼ぶ
（見本：`experiments/yummy-map40b-20261223/train_map40b/train.py` の `require_verified()`）。`ELF_EVAL_WORKER` のある評価プロセスと、評価だけの設定では何もしない。

## 終了コード

| コード | 意味 |
|---:|---|
| 0 | 合格 |
| 1 | 違反あり（検査できない手本が同時にあっても 1） |
| 2 | 引数・設定・例外ファイルの誤り。例外の期限切れもここ |
| 3 | 検査できない（記録不足、未対応の形式、入口やエンジンを読み込めない、`--entry` なし） |
| 78 | `gate.py`・`gate.require` が学習の開始を拒否した |

## 例外ファイル `policy/`

`common.json` は全デッキ共通（手札誘発の一覧、`gate.py` 用の `gpu_tools`）、`<デッキ>.json` はデッキ別。書き方は既存のファイルに合わせる。
誤字や知らない項目も終了コード 2 で止める。

- `eval_sets`：評価セットの役割。`heldout` は未知の手札で、学習側との重複は 0 件（例外なし）。`recall` は手本の再現テストで、重複数だけを残す。
  登録のない評価セットは `heldout` とみなす。役割は評価セットごとに決まる。同じ 5 枚が `recall` のセットにあっても、
  別の未登録セット（`CASES` など）にもあれば `heldout` として重複を違反にする。指定は次の 3 種類。
  - `path` + `split`：手本フォルダの `<split>-index.json`
  - `path` + `key`：手札の一覧の JSON（`splits.final` のように項目をたどる）
  - `entry_attr`：学習入口の変数（`CASES` など。`--entry` のときだけ調べる）
- `eval_seeds`：独立シード評価の config の `seed` と対局の組数。評価は `seed + 99` から配牌シードを引くので、その値も合わせて調べる。
- `rule_exceptions`：デッキの方針として正しいもの。項目 2・3、カード単位。`review_on` が必須。
- `case_waivers`：直すまでの一時的な許可。項目 2〜4、手本 1 本ずつ。`observations.npz` の sha256 と、承認日から 30 日以内の期限が必須。

誤検知は例外で隠さず、規則を直して `tests/test_verify.py` にその局面を足す。

テスト：`python3 -B -m unittest tests.test_verify tests.test_verify_gate`（Docker・GPU 不要）。本物のエンジンでの項目 4 は、`tests/test_verify.py` の冒頭のコマンド
（`TestRealEngine`）。`v_gate0/` はゲートを接続する前、`v_sol0/` は独立レビューの指摘 6 件を直す前の控え（ここからは実行しない）。
