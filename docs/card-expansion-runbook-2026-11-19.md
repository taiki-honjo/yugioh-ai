# 手順書：新カード 123 種の追加と AI カード一覧の全カード化（2026-11-19）

実行担当：Hydrogen。作成：Claude（調査結果は本書 §2 に記載。再調査は不要だが、着手前に §2 の各値を自分で確認すること）。

## 0. 目的と範囲

| 段階 | 内容 | 本書の対象 |
|---|---|---|
| ① | 最新DBにしかない新カード（約 115 種）をエンジンで使えるようにする（カードDB行＋効果スクリプト） | 対象 |
| ② | AI のカード一覧（vocabulary）を全カード（エンジンが動かせる全カード＋①）に広げ、既存の学習済み AI を引き継ぐ | 対象 |
| ③ | 新カードを含むデッキで学習して AI に覚えさせる | **対象外**（デッキと実行はユーザーが決める。①②完了の報告で止まる） |

ゴール：①②の後、**既存カードの挙動・既存 AI の判断が一切変わらない**ことを確認したうえで、新しい runtime / vocabulary / 変換済みチェックポイント一式と切替手順がそろっていること。既存のファイルは上書きしない（すべて新しいディレクトリに作る）。

## 1. 守ること（ユーザーの決まり事）

- 返答・報告は日本語。
- **コミットしない**（ユーザーに頼まれた時だけ）。
- **動いている GPU 学習に干渉しない**（`docker ps` で `newdecks-rl-*` 等を確認。止めない・その runtime / locale / checkpoints を書き換えない）。
- リプレイサイトをブラウザで開かない。リプレイの新規保存・公開をしない（対戦画面の学習用記録 `duel_arena/training-games/` は許可済み、ただし書き換えない）。
- 対戦画面（`duel_arena`、ポート 8765）はユーザーが使っている可能性がある。再起動の前に `curl -s localhost:8765/api/state` で `step_count`/`done` を見て、対局中（done=false かつ step_count>0）なら再起動しない。
- 採用（どの AI を使うか）はユーザーが決める。本書の作業は「使える状態にして報告」まで。
- **カードDB（cards.cdb）は WAL モード。ホストで `sqlite3.connect(path)` と普通に開かない。** 開くと `cards.cdb-shm` / `cards.cdb-wal` が消え、読み取り専用マウントのコンテナが「unable to open database file」で起動できなくなる（2026-11-19 に一度発生・復旧済み）。読むときは必ず `sqlite3.connect(f"file:{p}?immutable=1", uri=True)`。書き込みは新しく作るコピーにだけ行う。
- 外部への通信はカードデータ・スクリプトの取得（GitHub raw / API）だけ。ユーザーの個人情報を送らない。User-Agent は汎用名（例 `DuelArenaCardFetcher/1.0`）。

## 2. 調査済みの事実（2026-11-19 時点）

### 2.1 エンジンとカードDB
- 学習・対戦で使う runtime：`experiments/artmage-autonomous-university-gpu-20261112/runtime/`
  - 効果スクリプト：`runtime/card-scripts/`（13,576 ファイル。`utility.lua`/`procedure.lua`/`constant.lua` 含む）
  - カードDB：`runtime/agent/assets/locale/{en,ja}/cards.cdb`（各 15,019 枚、WAL）。**エンジンが読むのは en**（`ygoai/utils.py` の `init_ygopro("YGOPro-v1","english",…)` → `locale/en/cards.cdb`）。ja は表示用。
  - 学習コンテナ（`experiments/newdecks-rl-20261116/code/docker.sh`）は `locale-<名前>/` の私的コピーを `runtime/agent/assets/locale` に rw でマウントし、ネイティブ .so（`experiments/opponent-dracotail-verify-20261115/native/…so`、sha a203d60b…、白き竜の落胤 alias 修正版）を上にマウントする。ピン：`ARTMAGE_NATIVE_SHA256`、`ARTMAGE_CARDS_CDB_SHA256`（ja cdb、103c8455…）。
  - 対戦画面は表示用拡張の .so（`experiments/arena-target-native-20261119/native/`、ゲーム処理は a203d60b と同一）を使う。`duel_arena/catalog.py` の `NATIVE_SO` / `CARDS_CDB_*` / `CODE_LIST_FILE`。
- 最新の日本語DB（表示用に取得済み）：`duel_arena/card_data/ja-latest-cards.cdb`（mycard/ygopro-database `locales/ja-JP`、2026-11-16 コミット 25b530b0、15,221 枚）。英語版は同リポジトリ `locales/en-US/cards.cdb`（未取得。①で取得する）。
- エンジンDBに無いカード：202 コード。うち 79 は既存カードの別イラスト・同名コピー（alias が近い、または alias 先と同名）→ **追加不要**。本当に新しいカードは **123 種**（一覧の作り方：`duel_arena/fetch_card_data.py` の `_is_duplicate` と同じ判定で、ja-latest にあってエンジン ja DB に無いもの）。

### 2.2 新カードのスクリプト
- 公式の `mycard/ygopro-scripts` master・`Fluorohydride/ygopro-scripts` master・各 pre-script リポジトリ・ProjectIgnis には **無い**。
- **`mycard/ygopro-scripts` のブランチ `develop-260829` に 122 種ある**（tree API `git/trees/develop-260829?recursive=1` で `c<code>.lua` を検索）。無いのは **64537714** の 1 種。
- develop-260829 の `utility.lua` は今の runtime と同一。`procedure.lua` はシンクロ素材の「Require」処理が違う（`EFFECT_SYNCHRO_MATERIAL_REQUIRE` 系）。`constant.lua` の新定数は `EFFECT_OPPO_SELECT_SPSUMMON_ZONE` と `EFFECT_SYNCHRO_MATERIAL_REQUIRE` の 2 つ（どちらもコア C++ の対応が必要）。
- 122 種のうち要注意：
  | コード | カード | 使っているもの | 方針 |
  |---|---|---|---|
  | 12845564 | Angelechy Endgame Problem | `EFFECT_OPPO_SELECT_SPSUMMON_ZONE`（コア新機能） | **今回は除外** |
  | 31439641 | 鬼神童鵄 タマヨリ | `aux.RegisterSynchroMaterialRequire` / `EFFECT_SYNCHRO_MATERIAL_REQUIRE`（コア＋procedure 新機能） | **今回は除外** |
  | 17223202 / 24672129 / 24780790 | アマゾネスの鎖使い／香水戦術／Chaospawn Bishop | `CATEGORY_DECK_SPSUMMON`（スクリプト内で `0x800000000` を定義している） | そのまま |
  | 23956724 / 60344723 | 高嶺の天仙カリン／**無垢なる絆 アルトメギア** | `CATEGORY_DECK_SPSUMMON`（定義なしで使用） | 新 runtime の `constant.lua` 末尾に `CATEGORY_DECK_SPSUMMON=0x800000000`（未定義時のみ）を追加。今の constant.lua は 64bit カテゴリ（`0x400000000` 等）に対応済み |
  - 残り約 115 種は今のコアに登録済みの関数だけを使っている（`Duel./Card./Effect./Group.` の呼び出しをコアの登録名と照合、`aux.` は utility/procedure と照合済み）。ただし静的照合なので、①の動作テストで必ず確かめる。

### 2.3 AI のカード一覧（vocabulary）とモデル
- 今の一覧：`experiments/meta-opponents-20261107/run-20261107-224631/code_list.txt`（415 行、sha aeb5be89…、`artmage_pins.py` の `vocabulary` でピン）。1 行目＝ID 1。ID 0 は「不明」。
  - 前例：`experiments/ousen-g-check-20261113/code_list.txt` は上の 415 行＋`46502744`（応戦するG）を末尾に足した 416 行（追記のみの拡張）。どのチェックポイントがこれを使ったか確認し、使っていれば新一覧でも ID 416＝46502744 を守る。
- モデル（`ygoai/rl/jax/agent.py` の `Encoder`）：`embedding_shape=None` のとき `n_embed, embed_dim = 999, 1024`、テーブルは `1+n_embed` 行（ID 0..999）。全モデル生成箇所が `embedding_shape=None`（例 `duel_arena/engine.py` の `AGENT = RNNAgent(**asdict(ModelArgs()), embedding_shape=None)`）。
- チェーンヘッド（`chain-head.flax_model`）にも ID の埋め込みがある：`nn.Embed(1000, 8, name="action_card")(jnp.clip(ids,0,999))`、`nn.Embed(1000, 8, name="chain_card")(jnp.clip(chain[:,2],0,999))`。定義箇所：`duel_arena/engine.py`、`experiments/artmage-autonomous-university-gpu-20261112/code/compat/opponent_article_bc_common.py`（学習側）。**ID が 999 を超えると clip で衝突する**ので、ここも広げる必要がある。
- 観測の ID は `cards_` の先頭 2 列（2 バイト、`decode_id`）→ 65,535 まで表せる。
- チェックポイント例：`experiments/newdecks-rl-20261116/run-dracotail-20261119/checkpoints/*/`（`base.flax_model` 約 17MB、`chain-head.flax_model`、`opt_state.msgpack`、`manifest.json` に sha）。

## 3. 段階①：新カードをエンジンに入れる

作業ディレクトリ：`experiments/card-expansion-20261119/`（新規。ここだけに書く）。

1. **取得**（`sources/` に保存、取得元・コミット sha・取得日時を `sources/manifest.json` に記録）
   - mycard/ygopro-database の `locales/en-US/cards.cdb` と `locales/ja-JP/cards.cdb`（ja は `duel_arena/card_data/` と同じ版であることを sha で確認）。
   - mycard/ygopro-scripts `develop-260829` の新カード 122 種の `c<code>.lua`、および比較用に同ブランチの `constant.lua` / `procedure.lua` / `utility.lua`。
2. **新 runtime の材料を作る**（既存 runtime は触らない）
   - `runtime-overlay/card-scripts/`：既存 `card-scripts/` の完全コピー＋新スクリプト（除外 2 種を除く 120 種）＋ `constant.lua` への `CATEGORY_DECK_SPSUMMON` 追記（§2.2）。`procedure.lua` は**変えない**（既存カードの挙動を変えないため）。
   - `runtime-overlay/locale/{en,ja}/cards.cdb`：既存 DB のコピー（immutable で読み、新ファイルへ書く）に、新カード 120 種の `datas`/`texts` 行を最新 DB から追加。既存行は 1 行も変えない（追加後に既存 15,019 行のハッシュ比較で確認）。**新しい DB は `PRAGMA journal_mode=DELETE` にしておく**（読み取り専用マウントでも開けるように）。`strings.conf` は既存のまま（新しい `!setname` が必要なら ja/en の最新版との差分だけ追記し、記録する）。
   - 白き竜の落胤の alias 修正はネイティブ側（.so）なので DB は変えなくてよい。新カードに「遠い alias（|alias−code|≥10）」を持つものがあれば一覧にして報告（同じ不具合の対象になる）。
3. **既存カードの挙動が変わらないことの確認（合格条件・必須）**
   - 新 runtime（新 card-scripts・新 locale をマウント）で、次を既存 runtime と同じ結果になるまで比べる：
     - `duel_arena/training-games/*.json` の 4 局を手順どおり再生し、全ステップの state hash が記録と一致（再生方法は `experiments/newdecks-rl-20261116/code/arena_demos.py` の `convert()` と同じ。出力は作業ディレクトリへ）。
     - Dracotail の opening test（`newdeck_rl.opening_test`、`experiments/newdecks-rl-20261116/run-dracotail-20261119/checkpoints/` の s0048 と start）で合格数が既存 runtime と同一。
   - 1 つでも違えば**そこで止めて報告**（原因を推測で直さない）。
4. **新カードの動作テスト**
   - 新カードごとに、そのカードを 3 枚入れた試験デッキ（土台は今のカタログデッキのどれか、40 枚に調整）を作り、ランダム方策の自己対戦を N 局（目安 20 局×2 席）回す。
   - 見るもの：Lua エラー（エンジンのログ・例外）、エンジン停止・タイムアウト、そのカードの効果が一度でも選択肢（Activate 等）に出たか。
   - 結果を `tests/new-cards-report.json`（カードごとに 局数・エラー数・発動選択肢の出現回数・最初のエラー文）と人が読める要約に出す。エラーが出たカードは「除外候補」として報告（直す場合はユーザーの判断を待つ）。
5. **成果物**：`runtime-overlay/`、`sources/`、`tests/`、`README.md`（何をどこから入れたか、除外したカードと理由、検証結果、使い方＝どのパスに何をマウントするか）。

## 4. 段階②：AI のカード一覧を全カード化

1. **新しい一覧** `vocab/code_list-all.txt`
   - 先頭は今の 415 行を**同じ順で**そのまま（ID 1..415 を保つ）。§2.3 の応戦するG の前例を確認し、使われていれば 416 行目は `46502744`。
   - その後ろに、エンジン（①後の en DB）が動かせる残りの全カードを**コード昇順**で追記。トークンも含める。
   - 別イラスト・同名コピー（`duel_arena/fetch_card_data.py` の `_is_duplicate` 判定）は、**元カードと同じ ID になるのが望ましい**。ネイティブが一覧をどう引くか（`init_module(db, code_list, decks)`、`ygopro.h` の card_ids_ の作り方）を読み、alias で元カードの ID に寄せられるなら寄せる。寄せられない場合は別 ID のまま追記し、その旨を README に書く（勝手にネイティブを改造しない。必要なら提案として報告）。
   - 行数 N を記録。
2. **容量（埋め込みテーブルの行数）を決める**：今後の追記のため余裕を持たせる（目安 `CAP = 20000`、N より大きい値）。以後、一覧は**追記のみ**（順序を変えない）を README とコードのコメントに明記。
3. **モデル定義の変更**（コピーした新しいファイルに入れる。既存の学習・対戦のコードは、切替の承認まで旧のまま）
   - `Encoder` の `embedding_shape` に `(CAP, 1024)` を渡す（テーブル `CAP+1` 行）。
   - チェーンヘッドの `action_card` / `chain_card` の `nn.Embed(1000, 8)` と `clip(…, 0, 999)` を `CAP+1` / `CAP` に。
   - `grep -rn "999\|1000\|embedding_shape\|code_list\|_IDS" ` で、学習・評価・対戦画面・変換ツール（`elf_train.py`、`newdeck_rl.py`、`artmage_rl_backend_v2.py`、`duel_arena/engine.py`、`arena_demos.py`、`compat/*.py` など）の ID の上限・一覧の読み込みを全部洗い出し、表にして README に残す。
4. **チェックポイントの変換**（`tools/expand_checkpoint.py`、入力は読むだけ、出力は新ディレクトリ）
   - base：ID 埋め込み（形 `(1000,1024)`）を `(CAP+1,1024)` に。**行 0..415（または 416）は完全コピー**。新しい行は **行 0（不明カード）のコピー**で初期化（初めて見るカードを「正体不明のカード」として扱わせるため。行 0 が本当に「不明/裏向き」に使われているか `decode_id` と観測の作り方で確認し、違えば報告して判断を仰ぐ）。旧テーブルの行 417..999（未使用の初期値）は捨てる。
   - chain-head：`action_card` / `chain_card`（形 `(1000,8)`）も同様（行 0..415 コピー、新行は行 0 のコピー）。
   - `opt_state.msgpack`（Adam の mu/nu）：同じ形に広げ、新しい行は 0。学習を再開できる形にする。
   - `manifest.json` を新しい sha で作り直し、元のチェックポイントのパスと sha を `source` として記録。
   - 対象：ユーザーが使っている（使いそうな）チェックポイント。少なくとも Dracotail s0048 と start、Clown・SkyStriker・エルフェンノーツ（Artmage）の現行の採用候補、対戦相手プールのモデル（各 run の `config.json` の `opponents`）。一覧を作ってから変換。
5. **同じ判断をすることの確認（合格条件・必須）**
   - 既存の観測データ（`experiments/dracotail-ai-20261115/demos/*/…/observations.npz` などのデモ、`experiments/newdecks-rl-20261116/arena-demos-dracotail/train/*/observations.npz`）を旧モデル＋旧一覧と、新モデル＋新一覧に通し、**logits と value が一致**（最大絶対差 ≤ 1e-5。ID 0..415 の行が同一なので本来は完全一致）。
   - 新 runtime＋新一覧＋変換済みモデルで §3.3 の opening test を回し、合格数が旧と同一。
   - 新カード入りの試験デッキで数局回し、エラーなく最後まで進む（ID が 999 を超えるカードが盤面に出る局面を含むこと）。
6. **性能とサイズの記録**：変換後のモデル／チェックポイントの大きさ、GPU で 1 更新ステップの時間（旧との比較）を README に。

## 5. 切替（ユーザーの承認後にだけ行う）

- ①②の合格を報告し、ユーザーが「切り替えてよい」と言ってから：
  - 学習用：新しい `docker.sh`（例 `experiments/card-expansion-20261119/code/docker.sh`）で新 card-scripts / 新 locale / 新一覧をマウント。新しいピン（cdb sha・vocabulary sha）を設定。**今動いている学習・既存の run ディレクトリは変えない**（次に始める run から使う）。
  - 対戦画面：`duel_arena/catalog.py` の `CARDS_CDB_*`・`CODE_LIST_FILE`・モデル一覧を新しいものへ（変更前に `*.before-card-expansion.snapshot` を残す）。`duel_arena/run_arena.sh` のマウントも合わせる。リプレイ読込の環境ハッシュ照合（`engine.py` の `NATIVE_SO_EQUIVALENT` と同じ考え方）で、旧版で保存したリプレイも読めるようにする。8765 の再起動は §1 の確認をしてから。
- 切り戻し手順（旧ファイルへ戻す方法）を README に書いておく。

## 6. 報告（①②完了時、日本語で）

- 入れた新カードの数と一覧、除外したカードと理由（コア新機能の 2 種、64537714、テストでエラーが出たもの）。
- 合格条件（§3.3、§4.5）の結果を数字で。
- 新しい一覧の行数 N、容量 CAP、別イラストの扱い、変換したチェックポイントの一覧。
- モデル・チェックポイントの大きさと学習速度の変化。
- 段階③の提案（新カードを覚えさせるにはどのデッキでどう学習するか。例：エルフェンノーツ／アルトメギアの新規を入れたレシピ）。実行はしない。

## 7. 止まって相談する条件

- 既存カードの state hash・opening test・logits が 1 つでも一致しない。
- ネイティブ（C++）やコアの改造が必要になった。
- 実行中の学習のファイルを変えないと進めない。
- 新カードの半数以上が動作テストでエラーになる。
- ディスク使用が想定（チェックポイント変換で数十 GB）を大きく超える。
