# 大学PCでのArtmage自動学習：準備の報告（2026-11-12）

依頼：[自動学習の引き継ぎコンテクスト](claude-artmage-autonomous-training-context-2026-11-12.md)。
**本運転はまだ開始していない**（主rootは `registered`、`STOP=now`）。以下は準備・修正・試運転の結果と、開始時の条件案。

## 1. PCと実行環境

| 項目 | 内容 |
| --- | --- |
| OS / CPU / RAM | Ubuntu 24.04.5 / AMD Ryzen AI MAX+ 395（16コア32スレッド）/ 30 GiB、swap 8 GiB |
| GPU | Radeon 8060S（gfx1151、ROCm 7.2.3）。**使わない**（下記） |
| 空き容量 | 約1.3 TB |
| 共用状況 | 他ユーザーのサービス（ClickHouse、Next.js、docker等）が常駐。sudoなし |
| Python | `~/.local/opt/ygo-ai-univ/env310`（micromamba・conda-forge、Python 3.10.22）。JAX 0.4.28 CPU版・flax 0.8.4・optax 0.2.2・numpy 1.26.4・torch 2.3.1+cpu など自宅と同じ版（CUDA系を除く）。一覧：`migration/requirements-university-20261112.txt` |
| デバイス | **CPU**（開始前に決定、途中で切り替えない）。JAX 0.4.28のROCm版はgfx1151の対象外。開始後に別環境でJAX 0.9.2（ROCm 7）を試し、推論は動いたが学習の更新（逆伝播）がGPUカーネルで落ちた（`experiments/artmage-autonomous-university-20261112/preflight/gpu-feasibility.md`） |

## 2. 新しい領域と私有runtime

- 領域：`experiments/artmage-autonomous-university-20261112/`（最初に `STOP=now`）。README：同ディレクトリ。
- 旧資産の絶対パス（`/home/hatk8/projects/yugioh-ai`）は、子ジョブを `bwrap` の名前空間で動かし、リポジトリ全体をその旧パスへ
  **読み取り専用**で見せることで解決した。旧コード・manifest・リンクは一切書き換えていない。書き込めるのは運転rootのみ。
- 私有runtime：Elfnotes runtimeの core/fmt/SQLiteCpp/unordered-dense/card-scripts と opponent-article の agent を複写
  （複写元とハッシュ一致を `runtime-manifest.json` に記録）。自己完結のCMakeでGCC 11（conda-forge）によりビルド。
  GCC 13は `ygoenv/core/spec.h` の曖昧な初期化でビルドできなかった。concurrentqueue 1.0.3のヘッダを取得（ハッシュ記録）。
- 修正後native：`a29eed3585fabf25efcac042f25c9b4dd4e5c90880da0c9e0c0cf3b12918a931`（旧native `19a60f38…` とは別物として登録）。

### 2.1 引き分けと終局情報の修正（`runtime-patches/ygopro.h.patch`）

- 勝者がPLAYER_NONE（2）など0/1以外なら、どちらの席にも報酬0（旧：最後の判断側に−1）。
- `MSG_WIN` で `players_[2]` / `players_[1-2]` を参照しない。
- `info:raw_winner` / `info:raw_win_reason` を追加（自然終局のMSG_WINの生値、無ければ−1）。終端stepの早期returnより前に書く。
  判断上限（LP判定で上書きされるwinner_）やnative timeoutの仮状態では−1。観測配列・語彙・次元は不変。
- テスト用フックは `-DARTMAGE_TEST_HOOKS` のビルドだけに入る。フックのソースを含めても本番nativeのハッシュは同一。

### 2.2 実エンジンでの確認（`preflight/summary.json`、乱択の技術確認46局、学習・評価とは別）

- **同等性**：同じseed・同じ乱択列の12局（4,185 step）で、自宅native `19a60f38…`・未修正の再ビルド・修正版の観測・報酬・フラグが
  全stepで一致。修正は終局情報以外を変えない。
- **終局経路**（実際のcoreの勝敗判定 → MSG_WIN）：PLAYER_NONE（理由1・2）→ 報酬0・raw_winner 2・termination_reason 0。
  勝者0/1 → 正しい符号。判断上限 → truncated・termination_reason 1・raw_winner −1。native step timeout（テスト用遅延）→
  termination_reason 2・raw_winner −1（引き分けと混同しない）。対局途中の解放 → live_duels 1 → 0。

## 3. 自動運転の実装

| ファイル | 役割 |
| --- | --- |
| `scripts/artmage_continuous.py` | controller（標準ライブラリのみ）。register / start / status / stop / resume / run |
| `scripts/artmage_rl_backend.py` | 子ジョブ。train（1区間）/ evaluate（128戦＋展開13件） |
| `config/artmage-continuous.json` | 設定 |
| `tests/test_artmage_continuous.py` | エンジン無しのテスト21件（全件成功） |

- 学習則は旧実験と同じ：`rlt_model.py`（PPO＋旧40系列の復習、`7b3e77e6…`）、`rlt_train` の window・bootstrap・GAE・chunk、
  `hb_data` の復習sampler をハッシュ照合して**そのまま**使う。学習率1.5e-5、復習係数5、毎更新2系列など。
- 報酬：生の終局勝者と学習席から計算（勝+1・負−1・自然な引き分け0）。**timeoutと判断上限は、開いているwindowのその局の
  学習判断を更新から除外**し、結果を作らない（引き分けとして数えない）。旧規則の「判断上限は報酬0」から変えた点。
  終局情報が欠けた自然終局は技術異常として停止。
- 相手は固定（b9c7751f…）。席ごとにparams・RNN・表示形式補助を分離。学習は両者サンプリング、評価は両者argmax。
- 後片付け：close → 呼び出し側の参照を外す → GC → live_duels確認、の順（`artmage_entry.release`）。
- checkpoint：base/head・Adam状態・PRNG key・復習sampler状態・カウンタを一時ディレクトリへ書き、**同じプロセス内で**再読み込みして、
  40系列でlogits差0・argmax・補助適用後の行動・有限値・optimizer全要素・key・samplerの一致を確認してから改名で公開。
  失敗したものは `.failed-*` に残し、latestにしない。latestはcontrollerが原子的に更新。
- 再開の範囲：重み・Adam・乱数・sampler・カウンタは戻る。native対局・RNN履歴・未確定rolloutは保存しないので、再開時は新しい対局から
  （途中まで含む完全一致の再開ではない）。seedは使った位置から先へ進み、戻さない。
- 評価：初回に開始モデルの基準（固定相手と64 seedペア×先後＝128戦＋展開13件）、以後は定期と終了時。勝・敗・自然引き分け、
  勝率W/N、勝点率(W+0.5D)/N、先後別、step limit・timeout・異常のペア除外。区間はseedペア単位（勝率は既存の
  `paired_wilson_ci95`、勝点率は固定seedのペアbootstrap）。山札枚数は取得できないのでnull。
- 研究用best：確認済みペア56以上で、現在のbestより勝点率が高い場合のみ更新。**次の区間は評価結果にかかわらずlatestから**。
  展開の喪失・新成功は基準との差として記録。本番採用・共通レジストリ更新はしない。
- 停止・異常：技術異常（非有限、明確な情報露出、ハッシュ不一致、終局情報・保存検証の失敗、未知の例外）は再試行せず停止。
  クラッシュ・watchdog・メモリ不足は最後の検証済みcheckpointから最大2回まで再試行、同種3回で停止。中断したジョブの判断数は
  最後のheartbeat＋開いていた1局の上限4,000として保守的に計上。
- 常駐：`systemd-run --user` の一時ユニット（Restart=no、ログオン時の自動開始なし）。ユーザー `ubuntu` の **lingerを有効化**
  （`loginctl enable-linger`、戻すときは `loginctl disable-linger`）。ユニットはログインセッションではなく `user@1000.service`
  配下で動く。子ジョブはプロセスグループごと停止し、root単位のOSロックで同時に2つ動かない。

## 4. 試運転（`trial-runs/`、別root・別seed・別ユニット、本運転の記録とは別）

| 確認 | 結果 |
| --- | --- |
| 基準評価の再現 | 開始モデルの展開13件の成否（g06のみ不成功、12/13）が、旧runtime・自宅GPUで記録された結果と完全に一致 |
| 学習区間 | 2,630判断・84更新・6局（全て自然終局）。損失・更新は有限、approx-KL約3e-4 |
| 保存検証 | logits差0.0、argmax・補助後の行動・optimizer・key・samplerすべて一致（各checkpoint） |
| 継続 | 2区間目以降がlatestから再開し、局番号・席の交代・seed位置が連続。定期評価後もlatestから学習 |
| 評価が悪くても継続 | 終了時評価が基準より低くbestは開始モデルのまま、latestは更新され続けた |
| 予算上限 | 判断上限で対局を規則どおり切り、検証済み保存 → 終了時評価 → `env_decision_cap` で停止 |
| 通常停止 | `stop` → 次のwindow境界でexact bootstrap・保存・停止、`STOP=now`、プロセス残り0 |
| 再開 | `resume` → 直前のcheckpointと次の局番号から再開、コンパイルはキャッシュで数秒 |
| 即時停止 | `stop --now` → 5秒以内に子を停止、`signal`で停止、latestは不変、プロセス残り0 |
| クラッシュ | 子をSIGKILL → crash記録・保守的計上・60秒後に再試行。この試験で、bwrapだけが死ぬと中のPythonが残る不具合を見つけ、
  プロセスグループ停止・`--die-with-parent`・OSジョブロックで修正（修正後に残存0を確認） |
| 二重起動 | 実行中の `start` は拒否。2つ目のジョブプロセスはジョブロックで技術異常になる |
| 技術異常 | 改変したcheckpointからの再開は `checkpoint file changed`（technical）で停止 |
| 再開拒否 | 上限を使い切った運転の `resume` は拒否（試運転で確認） |

試運転の評価は4ペア8戦の動作確認で、成績の比較には使えない。

**速度**：CPU 1コアで約3.5〜3.9環境判断/秒（更新1回約7.8秒が支配的。ops が小さくXLAは並列化しない）。
旧GPU実験（約41判断/秒）の約1/11。XLAの永続コンパイルキャッシュで、2回目以降のジョブ起動時のコンパイル約200秒→約18秒。

## 5. 開始時の条件案（承認待ち）

| 項目 | 条件案 |
| --- | --- |
| PC / デバイス | このPC / CPU（JAX 0.4.28） |
| 開始モデル | `7f4ee702…` / `4f099640…`（例外付き研究候補、candidateとstopped-stateが同一）。初回だけAdamを新規作成 |
| 固定相手・評価相手 | `b9c7751f…` / `77191d5d…`（自動更新しない） |
| 運転時間 | 最大6時間（学習・評価・待機の合計。最後の30分は終了時評価に確保） |
| 判断数 / 学習対局 / 評価対局 | 最大1,048,576 / 8,192 / 2,048（6時間では時間が先に尽きる） |
| 区間 | **8,192環境判断**（約40分）ごとに検証済み保存。文書案32,768から変更 |
| 定期評価 | **32,768環境判断ごと**＋開始時の基準＋終了時。文書案98,304は6時間で一度も到達しないため変更 |
| 学習則 | 旧実験と同一（lr 1.5e-5、復習2系列・係数5、PPO設定、価値は上限なしMSE） |
| 1局の上限 | 4,000判断、native timeout 30秒 |
| 資源 | MemoryMax 5G、swap 0、CPUQuota 300%（実際は約100%）、Nice 10、最低空き8 GiB |
| 自動採用・自動起動 | なし |

見込み：6時間で約6〜7万環境判断（前回32,768の約2倍）、基準評価＋定期1回＋終了時評価。
時間上限を延ばす（例：24時間で約25万判断）かどうかはユーザーの判断。運転中に上限は変えない。

## 6. コマンド（試運転rootで実際に確認済み）

```bash
cd /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai
python3 scripts/artmage_continuous.py start
python3 scripts/artmage_continuous.py status
python3 scripts/artmage_continuous.py stop
python3 scripts/artmage_continuous.py stop --now
python3 scripts/artmage_continuous.py resume
```

チャットを閉じた後も `status`（または `experiments/artmage-autonomous-university-20261112/STATUS.md`）で確認できる。
Claudeのトークンは学習中に使われない。

## 7. 保持した資産と制約

- `migration/verify_transfer.py`：16,987ファイル・リンク、エラー0。Git管理下の既存ファイルの変更0。
  共通レジストリ `949f5e58…`、Elfnotes本番のSTOP・設定、旧Artmage記録・候補・台帳、共有runtimeは不変。
- 過去seedとの重複確認は、Git管理下のJSON/JSONL 757件（seedを含む55件、597個）の範囲。未移行の履歴は確認していない。
- 実際にログアウトしてサービスが残ることは、他のセッションを切れないため直接は試していない。lingerが有効で、ユニットが
  ログインセッション外（`user@1000.service`）で動くことを確認した。電源断・スリープ中は学習しない。
- 共用PCのため、他ユーザーの負荷で速度は変わりうる。

## 8. GPU版（2026-11-12追記）

CPU版の開始後、GPUを確認した（`experiments/artmage-autonomous-university-20261112/preflight/gpu-feasibility.md`）。
pipのJAX 0.9.2（ROCm 7.2.3）では逆伝播がGPUカーネルで落ちたが、AMDの `rocm/jax` コンテナ（ROCm 10.1、JAX 0.11.1）では
旧 `rlt_model.py` の更新がそのまま動き、CPUと数値も一致した。これを本運転に使う準備をした
（`experiments/artmage-autonomous-university-gpu-20261112/README.md`）。

- エンジン：同じソース・修正をPython 3.12向けに再ビルド（`65ca84cd…`）。自宅nativeと12局全stepで一致。
- 実行：`scripts/artmage_continuous_v2.py` / `artmage_rl_backend_v2.py`（v1はCPU版の登録のまま）。子ジョブはジョブごとのコンテナで、
  CPU版と同じ読み取り専用の配置・OSロック・保存検証。GPUを他のプロセスが使っていれば待つ。テストはv1・v2合わせて44件成功。
- 試運転：定常 **26環境判断/秒**（CPU版の約6.5倍）。保存検証（重みビット一致・logits差0.0）、クラッシュ再試行、定期評価、通常停止、
  再開、即時停止を確認。

### GPU版の開始条件案（承認待ち、登録済み・STOP=now）

| 項目 | 条件案 |
| --- | --- |
| デバイス | GPU（rocm/jax、ROCm 10.1、JAX 0.11.1、Python 3.12、image digest `9bd8fa61…`） |
| 開始モデル / 固定相手 | `7f4ee702…`/`4f099640…`（Adam新規） / `b9c7751f…`/`77191d5d…` |
| seed | CPU版と同じ計画（master 20261112）。評価の64ペアも同じで、CPU版の基準評価と比較できる |
| 上限 | 6時間（最後の30分は終了時評価）、判断1,048,576、学習対局8,192、評価2,048 |
| 区間 / 定期評価 | 32,768判断 / 98,304判断ごと（文書の初期案どおり） |
| 資源 | コンテナにメモリ8 GiB（swapなし、実測約2.5 GiB）、CPU 3、nice 10 |
| 見込み | 6時間で約40万環境判断（CPU版の約6倍）、定期評価3〜4回 |

切り替え時は、CPU版を通常停止する（検証済みcheckpointと記録は残り、v1で再開も可能）。GPU版はCPU版の続きではなく、
同じ開始点からの別の運転として扱う。

### 開始後（2026-11-12 19:49）

CPU版を通常停止（latest `000012430-j0003`、12,430判断・380更新）し、GPU版を開始した。GPU版の基準評価は68勝60敗0分・展開12/13で、
CPU版の基準評価と完全に一致。学習は約27判断/秒。基本線をGPU版とし、日常の操作は短い入口で行う：

```bash
python3 scripts/artmage.py status
python3 scripts/artmage.py stop
python3 scripts/artmage.py resume
```

### 変更1：24時間運転（2026-11-12 20:07）

ユーザーの依頼で、GPU版の運転時間を6時間から24時間に変えた。判断数（約26/秒では約11時間で1,048,576に達する）と評価対局
（98,304判断ごとの評価では約15時間で2,048に達する）が先に尽きないよう、判断数4,194,304・学習対局16,384・評価対局4,096に上げた。
通常停止（`000022771-j0002`）→ 設定変更 → `scripts/artmage_amend.py` で記録（`amendment-1.json`、元の登録は `registration.v0.json`）
→ 再開。seedは登録時の規則で8,192→16,384に延長し、既存の8,192個と評価seedは不変。見込みは約200万環境判断、定期評価20回程度。
