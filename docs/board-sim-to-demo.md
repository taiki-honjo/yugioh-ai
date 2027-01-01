# 盤面シミュレーターの手順を、学習用の手本にする

[board_sim_decode.py](../scripts/board_sim_decode.py) が復元した手順を、学習用デッキ・5 枚の初手・実戦の相手デッキで打ち直し、[scripts/verify](../scripts/verify/README.md) に合格した手本フォルダとして書き出すツールの説明。照合の基本の規則は [board-sim-reproduce.md](board-sim-reproduce.md)。

- ツール: [scripts/board_sim_to_demo.py](../scripts/board_sim_to_demo.py)
- テスト: [tests/test_board_sim_to_demo.py](../tests/test_board_sim_to_demo.py)（エンジン不要）

```bash
W=experiments/<フォルダ>; T="$PWD/scripts/board_sim_to_demo.py"
python3 scripts/board_sim_decode.py --json '<URL>' > $W/route.json
python3 $T check $W/route.json --deck SacredBeasts                     # デッキとの整合と、補う初手だけ（ホストでよい）
WORK=$W PREFIX=bsim CPUS=2 MEM=3500M scripts/docker/probe_container.sh "$T" play $W/route.json --deck SacredBeasts --seed 1 --out $W/line-1.json
WORK=$W PREFIX=bsim CPUS=2 MEM=3500M scripts/docker/train_container.sh "$T" export "$PWD/$W/line-1.json" --out "$PWD/$W/demos"
```

`ENGINE_DECKS` を既定から変えるときは、3 つのコマンドに同じ値を渡す。`export` には `play` の出力を何本でも渡せる（1 つの手本フォルダになる）。

| 段階 | エンジン | 内容 |
|---|---|---|
| `check` | 使わない | デッキの過不足、手札誘発のセット、初手の補完 |
| `play` | アリーナ（`probe_container.sh`） | 手順を照合しながら打ち、両席の選択番号を残す |
| `export` | 学習用（`train_container.sh`） | 同じ番号を打ち直して観測を記録し、`verify.py demos` の項目 2〜4 にかける |

2 段階に分けるのは、学習用のエンジンの一覧に、照合に要る情報（X素材・山札・複数枚の選択の途中経過）が無く、`verify` は学習用のエンジンしか認めないため。`export` は、次が `play` の記録（`decisions`）と同じことも確かめ、1 つでも違えば手本にしない。

- 両席のすべての選択: 手番・ターン・フェイズ・問い合わせの種類・チェーンの数・選択肢の数・番号と、選んだ手の中身（操作・カード・場所と列（`spec`）・効果・ゾーン・表示形式・応答値など）。
- 1 ターン目だけで終わること。2 ターン目以降の操作が残っていれば断る。
- 自分の最終盤面と、EXデッキの残り枚数。X素材と山札の枚数は、学習用のエンジンが出さないので比べない。

`export` は、エンジンを起動する前に `play` の出力の全項目（名前・型・項目どうしの整合）、`case_id`、デッキ、`verify` の設定を調べ、誤りは終了コード 2 にする。形式は `board-sim-line/2`。`/1` の出力は `play` からやり直す。

終了コードは、0 が成功（`export` は `verify` に合格）、1 が手本にできない（再現できない、規則に合わない、`verify` に不合格）、2 が入力・デッキ・設定の誤り（読めないファイル、既にある出力先、`verify` の policy が無い場合も）、3 がエンジンや資産が無い。75 は共通リソースガードの拒否。0 以外では、出力先に何も残らない。`play`・`export` とも、隣の一時ファイル・フォルダ（`.board-sim-*.tmp`）に作り、最後に上書きなしで移す。出力先が途中で作られていれば、空のフォルダでも置き換えずに失敗する。強制終了（SIGKILL）されると、一時ファイルだけが残ることがある。

## デッキと初手

- **デッキ**: 名前（`ENGINE_DECKS` の `<名前>.ydk`）か `.ydk` のパス。パスなら、`ENGINE_DECKS` にある同じ名前のデッキと中身が同じことも確かめる。同じ名前の `scripts/verify/policy/<名前>.json` が要る。カード番号は ASCII の数字だけを認め、メイン 40〜60 枚・EX 15 枚以下、同名 3 枚まで、メインと EX の所属（種類が `cards.cdb` で分かるカード）を調べる。相手のデッキも同じ。
- **必要なカード**: 途中と最後の盤面に同時にある枚数の最大、目標盤面、1 回の選択で一緒に選んだカード、操作の前の盤面にデッキ・EXデッキから選んだカードを足した枚数から数える。初手のカードは、メインデッキに要る。足りなければ、カード名と枚数を出して終了コード 2。名前が同じ別イラストは同じカードとして扱う。
- **補完**: 5 枚に足りない分を、手順に出てこないカードから選ぶ。サーチや特殊召喚で使うカードは引かない。手札誘発・罠・速攻魔法を先に、同名が重ならないように、`--seed` で決める（別の初動札が混ざると、その手順が最善でなくなりやすいため）。`--fill 'カード名か番号'` で指定でき、残りは自動で選ぶ。手順で使うカードは、要る枚数が残るときだけ指定できる。
- **山札**: 手順で使うカードを下、ほかを上に置き、それぞれシードで混ぜる。
- **相手**: 既定の一覧は、[AGENTS.md](../AGENTS.md) の学習相手（アリーナの全デッキから `SkyStriker` を除き、三幻魔を含める）の 6 つ: `Artmage`・`BrandedDracotail`・`ClownTroupe`・`ElfnotesKewlTune`・`LightDarkDarkMagician`・`SacredBeasts`。1 局の相手は `--seed` の順に選ぶ（1 が `Artmage`、2 が `BrandedDracotail`、…、7 で先頭に戻る）。`check`・`play` は一覧も表示する。`--opponent` で 1 つを指定できるが、`SkyStriker` は明示しても終了コード 2（`export` も同じ）。学習用デッキ（`--deck`）としては使える。初手 5 枚と山札はシードで決める。相手は発動も召喚もしない。

## Phase 2 の照合に足した規則

初手やデッキが違うと、問い合わせの出方が変わる。次だけを認め、ほかは理由を出して止まる。どれも、盤面の比較で食い違えば手本にしない。

- 補ったカードは、最後まで手札に残るものとして、途中と最後の盤面をサイトと比べる。サイトの「不明なカード」（ドローしたカード）には、補ったカードを当てない。
- 手札誘発などが一緒に候補になると、誘発効果の「はい・いいえ」がチェーンの選択に変わる。カードと効果が同じなら対応させる（逆も同じ）。
- サイトに無い任意の確認（「Ｓ召喚しますか？」など）には「いいえ」と答え、`assumptions` に残す。
- 手順がターン終了の前で終わっていれば、ターン終了を補い、`assumptions` に残す。

## 手本の方針（[AGENTS.md](../AGENTS.md)）

- **手札誘発のセット**: 手順にあれば `check`・`play` の時点で断り、打ち直した後にも調べる。一覧は `policy/common.json`。
- **罠・速攻魔法**: ターン終了を選ぶ直前に、エンジンが出すセットの選択肢が無くなるまで伏せる。列は 2・3・4・1・5 の順で、手順が後で使う列は最後に回す。`policy` の例外（光と闇ブラマジの「魂のしもべ」）は伏せない。伏せた直後の盤面から、実際に置かれたカードと列を決めて `auto_sets` に記録する。サイトとの比較で手札にあるものとして扱うのは、その組だけ。選んだ列に置かれなかったり、ほかの列に同じカードが残ったりすれば、手本にしない。手本の `board` には、伏せた後の盤面が入る。
- `--no-auto-set` を付けると伏せない。このとき伏せられるカードが残れば断る。魔法罠ゾーンが足りないなどで手札に残ったカードは、`left_in_hand` に空きの数と一緒に出す（エンジンが選択肢に出さないものは違反にしない。`verify` の項目 3 と同じ）。
- **召喚・セットの回数**: `summons`・`sets` に記録するだけで、合否に使わない。

`play` が出力するのは、Phase 2 の受け入れ条件（最後まで再現、目標盤面に到達、途中と最後の盤面がサイトと一致、カードスクリプトのエラー 0、2 ターン目に移った直後で停止、2 ターン目以降の選択なし、`mine` が 1 つ以上）をすべて満たしたときだけ。

## 出力

```
<out>/train-index.json            case_id・ok・kind・route・seed・decisions・loss_steps など
<out>/train/<case>/observations.npz   cards_・global_・actions_・h_actions_・chain・labels・loss・message・turn
<out>/train/<case>/record.json    fixture・make・hist・mine・board・hand・opponent_steps（空）＋ decision_log（両席の選択の中身）・auto_sets・filler・assumptions・board_sim
<out>/verify-demos.json           verify.py demos の結果。run の --replay-from に使える（target は作成中の一時フォルダの名前になる）
```

形式は Map40B の手本（`hist` 形式）と同じ。表示形式を選ぶ手の `loss` は 0。学習で使うには config の `elf_extra_demos` などに `<out>` を書き、`verify.py run` で検査証を作る。

## 公開サンプルの実測（2027-01-01）

シード 1〜12、相手は 6 デッキ（アルトメギア・エルフェンノーツ・道化・三幻魔・ドラゴンテイル・光と闇ブラマジ）を 2 シードずつ。デッキは既定の `engine-decks-20261215`。

| サンプル | 学習用デッキ | `play` | `export`＋`verify` 項目 2・3・4 | 備考 |
|---|---|---|---|---|
| 三幻魔 | `SacredBeasts` | 12/12 | 12/12 | 不明なカードは、シードにより 5 種類のカードで確認 |
| エルフェンノーツ | `ElfnotesKewlTune` | 12/12 | 12/12 | 12 本とも「Ｓ召喚しますか？」に「いいえ」 |
| 光と闇の儀式 | `LightDarkDarkMagician` | 12/12 | 12/12 | |
| ドラゴンテイル | `BrandedDracotail` | 12/12 | 12/12（仮の policy） | 正式な policy が無いので、そのままでは終了コード 2。10 本は、伏せた後に自動でターンが終わり、項目 3 は対象外 |
| 閃刀姫 | `SkyStriker` | 12/12 | 12/12（仮の policy） | 同上（policy が無い） |
| ヤミー | `Map40B` | — | — | 鎖縛竜ザレン、滅びの黒魔術師、燐廻の三弦猫、王のしもべ－ブラック・マジシャン、イリュージョン・オブ・カオスが無く、終了コード 2 |

仮の policy は、評価セットも例外も無い測定用のファイルで、リポジトリには入れていない。

上の表は最初の版の結果。両席の照合などを足した版では、三幻魔・エルフェンノーツ・光と闇の儀式をシード 1〜6（相手は既定の 6 デッキを 1 回ずつ）で確かめ直し、`play` も `export`＋`verify` 項目 2・3・4 も 18/18。

## 制約

- **`cards.cdb` の開き方**: カード名などの読み取り、`play` のエンジン、`export` で観測を記録するエンジンには、`?immutable=1` の URI を使う。共有の `ygoai/utils.py`（`init_ygopro`）はパスのまま渡すので、`export` のプロセスの中だけで包んで URI に直す。`export` の最後に動く `verify` の再生プロセス（`scripts/verify/replay.py`）は包んでおらず、いまもパスのまま（読み取り専用）で開く。
- **手順の良し悪しは判断しない。** サンプルと学習用デッキの方針（伏せずに手札に残す優先順位、先に使うカードなど）が合うか、補ったカードがあるときもその手順が最善かは、人が確かめる。`assumptions` も全件読む。
- **評価用の手札との重複（`verify` の項目 1）は調べない。** `verify.py run` で調べる。重複したら `--seed` か `--fill` を変える。
- 手札が 7 枚以上でターンを終えるときの捨て札は、選ぶ規則が無いので止まる。
- 相手の妨害は再現しない。
- 別の worktree では、`verify` は共有資産ルートのものを使う。この worktree の `scripts/verify` と中身が違えば、終了コード 3 で止まる。
- [board-sim-reproduce.md](board-sim-reproduce.md) にある、エンジンが未対応の問い合わせの制約も同じ。
