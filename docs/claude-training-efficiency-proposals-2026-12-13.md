# Claude用：AI学習の効率化に向けた現状分析と改善案（2026-12-13）

作成日：2026-12-13
対象リポジトリ：`https://github.com/taiki-honjo/yugioh-ai`（ローカル作業パス：`.yugioh-ai`）
調査時点 commit：`4bd19742c0266d40daae79c64429cb84ed1911c2`（未コミットの 11/14〜12/13 実験コード・ログを含む状態）

> **注意**：この文書の作成時点では、学習コード・設定・稼働中ジョブの変更や追加 GPU ベンチマークは行っていない。
> 以下では **「ログ・コード・実機状態から確認できた事実」** と **「提案・仮説（効果は未実測・要検証）」** を明確に分けて記載する。

---

## 1. Claude へ渡す際の依頼文例

> `docs/claude-training-efficiency-proposals-2026-12-13.md` を読んで、内容と現在の稼働ジョブ・最新ログを確認してください。
> 稼働中の学習ジョブ、既存の実験記録、採用モデル（`ADOPTED.json`・アリーナ）は変更しないでください。
> まずは「等価な高速化・省メモリ化（Phase 1）」と「PPO/Rehearsal バッチ化＋混合精度（Phase 2）」および「Rehearsal/初動維持のアルゴリズム改善（Phase 3）」について、影響範囲・実装計画・検証手順（ベンチマークと短時間 A/B テスト）を整理して提案してください。着手は私の承認後に進めてください。

---

## 2. 目的と守るべき前提

目的は、**同じ実時間・同じ計算資源で、初動（展開・誘発受け）を維持しながら対戦勝率をより速く・より高く伸ばす**こと、および**新デッキ追加・手本更新時の運用コストを下げる**こと。

作業時に守る前提：
1. **既存ラン・記録を壊さない**：稼働中ジョブ（調査時点は `experiments/four-deck-rl-20261129/run-elfnotes-handtraps-sb-20261213`）や過去ログ・チェックポイント・`ADOPTED.json` は上書きしない。検証は別実験ディレクトリ・opt-in 設定で行う。
2. **「等価な計算最適化」と「学習アルゴリズム変更」を分離する**：
   - 等価最適化（Phase 1）は、同じ重み・同じ更新内容・同じ検証契約（保存再現性・有限性・adapter 一致）を保つことを確認する。
   - アルゴリズム変更（Phase 2 以降）は、**同じ環境判断数**および**同じ壁時計時間**の両方で「初動合格数」と「先後ペア対戦スコア」を現行レシピと A/B 比較する。
3. **2026-11-14 調査（`docs/training-efficiency-review-2026-11-14.md`）以降の適用済み施策を重複計上しない**：
   - `fast_unroll`、`scripts/rl_speedup.py`（1,2,3,6,7）、`scripts/rl_parallel.py`（32 並列対戦＋バッチ推論＋10 区間ごとのワーカー再起動）、`rehearsal_every=4`、`async_eval`（CPU 4 ワーカー）はすでに現行レシピに適用済み。

---

## 3. 確認できている事実（実測・根拠付き）

### 3.1 ハードウェアと稼働状況（2026-12-13 07:25 UTC 時点）

- **CPU**：AMD Ryzen AI MAX+ 395（16 コア / 32 スレッド）
- **GPU**：Radeon 8060S（ROCm / `rocm/jax:rocm10.1.0_ubuntu24.04_py3.12_jax_release_0.11.1`、`devices=['rocm:0']`）
- **VRAM（`/sys/class/drm/card0/device/mem_info_vram_*`）**：合計 **96 GiB（103.1 GB）**、使用 **7.4 GiB（7.9 GB、約 7.7%）**
- **GPU 稼働率（`/sys/class/drm/card0/device/gpu_busy_percent`）**：稼働中に 0.4 秒間隔で 6 回採取したところ **24%, 59%, 65%, 56%, 37%, 25%**（空き時間が大きい）
- **システム RAM（`free -h`）**：合計 **30 GiB** に対し、**使用 28 GiB / 空き 267 MiB / Swap 2.9 GiB 使用中**
  - メイン学習プロセス：`continuation_tol.py` 約 **5.0 GB RSS**
  - CPU 非同期評価ワーカー（`ELF_EVAL_WORKER=0..3`）× 4 本：各 **2.4〜2.6 GB RSS**（計 **約 10.0 GB**）
  - エンジンワーカー（`scripts/rl_env_worker.py`）× 32 本：各 **330〜455 MB RSS**（計 **約 11〜12 GB**）

### 3.2 直近 5 ランの時間配分と学習推移

各ランの `log.jsonl`（区間 2〜最終区間の差分タイマーおよび checkpoint / imitation / eval ログ）から集計：

| ラン（デッキ） | デモ本数（最大長） | Stage-1 模倣 | 区間平均秒 / dec/s | `update_step` 比率（区間壁時計比） | `act_infer` + `act_host` | `env_wait` | 未計測ループ分 | 保存検証 1 回平均（合計） | 初動推移（開始 → 終盤） | 平均勝率推移（開始 → 終盤） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `four-deck-rl-20261129/run-elfnotes-handtraps-sb-20261213`（エルフ・稼働中 s85 まで） | 738 (147) | 6000 step / **1,457s** | 148.0s / 245.9 | **61.0%** (7,534s / 12,359s) | 11.2% (510+877s) | 11.2% (1,390s) | 14.5% (1,789s) | **230.8s** (9回=2,078s) | **281/347 → 103〜124/347** | 0.251 → 0.397 |
| `sacred-beasts-ai-20261212/run-20261213`（三幻魔・s179） | 72 (191) | 6000 step / **2,046s** | 180.1s / 204.9 | **71.2%** (22,789s / 32,001s) | 8.9% (998+1,845s) | 7.1% (2,260s) | 11.1% (3,550s) | 52.3s (19回=993s) | **45→63 → 5〜14/172** | 0.632 → 0.721 |
| `artmage-ai-20261128/run-one-card-20261212`（アルトメギア・s120） | 317 (152) | 1250 step / 329s | 158.0s / 232.3 | **66.7%** (12,518s / 18,756s) | 10.0% (737+1,139s) | 7.2% (1,354s) | 13.8% (2,577s) | **176.5s** (12回=2,118s) | 245/264 → 257/264 | 0.433 → 0.544 |
| `dracotail-ai-20261128/run-ppo-20261211`（ドラゴンテイル・s204） | 203 (97) | 0 step / 0s | 143.0s / 265.9 | **62.7%** (18,162s / 28,975s) | 11.5% (1,324+2,000s) | 8.8% (2,546s) | 14.0% (4,068s) | 56.5s (21回=1,186s) | 52/52 → 52/52 | 0.744 → 0.733 (best 0.769) |
| `lddm-ai-20261205/run-handtraps-20261210`（光と闇ブラマジ・s156） | 56 (177) | 1500 step / 579s | 171.0s / 217.7 | **69.0%** (18,201s / 26,371s) | 9.5% (1,009+1,490s) | 7.0% (1,853s) | 12.2% (3,226s) | 41.9s (17回=712s) | 49/56 → 49/56 | 0.645 → 0.739 |

- **共通の最重要事実**：推論（`act_infer`）はすでに全体の 3〜4% まで縮小しているが、**`update_step` が区間壁時計の 61〜71% を支配**している。またデモ本数が増えたエルフ（738本）・アルトメギア（317本）では、`verify_saved`（1回 177〜231 秒）と Stage-1 模倣（最大 34 分）の割合が急増している。

### 3.3 ミニバッチ・勾配・初動崩壊の定量データ

`run-elfnotes-handtraps-sb-20261213/segments/0010/minibatches.jsonl`（1,160 更新：PPO+Rehearsal 290 回、PPO 単体 870 回）等の集計：

- **更新サイズ**：
  - 1 区間（32,768 環境判断）あたり平均 **1,144〜1,192 回**の Adam 更新。
  - 各 PPO 更新の入力は `chunk_steps` 中央値 **16 手（`B=1, T<=16`）**。
  - `windows.jsonl` の 290 ウィンドウ中、246 件（84.8%）が途中打ち切り（`bootstrap='exact'`）、44 件（15.2%）が終端。
- **勾配ノルムの極端な偏り（seg 10）**：
  - `ppo_grad`：p10=`0.048` / **p50=`0.429`** / p90=`9.82` / p95=`15.03` / p99=`27.29` / **max=`103.53`**
  - `reh_grad_weighted`（`rehearsal_lambda=15.0`）：p10=`0.0002` / **p50=`0.0404`** / p75=`6.75` / **p90=`109.34`** / **p95=`224.07`** / **p99=`723.78`** / **max=`1,415.25`**
  - Rehearsal 実施回の **53.4% は `reh_grad_weighted < 0.1`（ほぼ空回り）**、一方 **22.4% は `> 10` の巨大スパイク**。
  - クリップ発動率（`combined_grad > 1.0`）：PPO 単体 **35.4%**、Rehearsal 併用 **63.1%**。
  - `ppo_reh_cosine`：平均ほぼ `0.000`（直交）。巨大スパイク時は合算クリップにより PPO 勾配が 1% 未満まで押し潰される。
- **エントロピーと初動の推移**：
  - エルフ稼働中ランでは `ent` が seg 2 の `0.605` → seg 44 の `0.842` → seg 86 の `0.896` と上昇し、初動検証が `start` の **281/347**（hand 169/200, ht 47/66）→ s0030 **236/347** → s0040 **108/347**（hand 57/200, ht 21/66）まで崩落（全チェックポイントが `opening >= 278` 不合格）。
  - にもかかわらず学習用デモ上の `reh_acc` は `0.9987〜0.9994` のまま高止まりしている（訓練デモは丸暗記しつつ、検証ランダム手札・誘発分岐への汎化と一貫性が崩れている）。
- **Stage-1 模倣による開始時点の対戦力低下**：
  - `run-elfnotes-handtraps-sb-20261213`：`start`（6,000 step 後）の平均スコアが **0.251**。
  - `artmage-ai-20261128/README.md` にも同様の記録（`run-random-hands-20261211` の 6,000 step 後が平均 **0.272**、準備運動なし s0015 より大幅に低下）。
- **その他コード上の確認事項**：
  - `dracotail` / `lddm` の `minibatches.jsonl` で `approx_kl` が一部 `NaN` / 非有限（1 セグメントあたり 3〜4 件、`ratio == 0` 等による `log(0)` 起因の可能性）。
  - `CAP=20000` 語彙拡張後の総パラメータ数は 24,123,355（うち `id_embed (20001, 1024)` が約 2,048 万 = 85%）。`card-expansion-20261119/tests/gpu-bench-report.json` では単体 `update_step` が `189.5ms → 197.7ms`（+4.3%）。

---

## 4. 改善案（カテゴリ別）

### A. 等価な高速化・インフラ改善（学習の中身を変えない）

#### A-1. `verify_saved` のバッチ推論化（即効・効果大）
- **該当**：`scripts/rl_speedup.py:171-251`（`make_verify_saved`）
- **現状**：全デモ系列（エルフ 738 本・51,762 手）に対し `for t in range(len(s['labels'])):` で 1 手ずつ `M.infer`・`reloaded.infer`・`positioned.act` を呼び出し、1 回の保存に **177〜231 秒**要している。
- **改善案**：
  1. 重み・optimizer・PRNG・sampler のビット一致確認は維持したまま、全系列の logits 比較を `fast_unroll`（`B=32〜64` バッチ）で一括実行する。
  2. `positioned.act` の検証も、生行動列はバッチ推論結果の argmax を再利用し、position adapter 層のみ Python で再生する（必要なら `reloaded` 側もバッチ推論結果から adapter を通す形にするか、10〜20 系列のみ逐次クロスチェック＋全系列バッチ比較）。
- **期待効果（見込み）**：1 回 `230s → 3〜10s`（ラン全体で 30 分前後短縮）。
- **検証**：現行 `verify_saved` と新版の `max_abs_logit_diff`・`argmax_equal`・`adapter_final_actions_equal` が一致することを実チェックポイントで確認する。

#### A-2. Stage-1 模倣の専用ステップ化と大バッチ化
- **該当**：`experiments/elfnotes-rl-20261114/code/elf_train.py:760-770`
- **現状**：Stage-1 は `H.step_fn(H.params, H.opt_state, zero_chunk, reh)` を `B=2` で呼んでおり、毎回ダミーの 32 手 PPO 順逆伝播を空回しして 24〜34 分かかる。
- **改善案**：
  - `ppo_loss` を一切計算しない専用の `imitation_step_fn` を用意する。
  - バッチサイズを `B=2 → B=16〜32` に引き上げ（学習率・ステップ数を調整して実測比較）、`demo_accuracy` の間隔も見直す。
- **注意**：バッチサイズ変更は最適化軌跡を変えるため、A/B で開始時 `opening` と対戦スコアを確認する（純粋に `zero_chunk` 削除だけなら完全等価）。

#### A-3. `rl_env_worker.py` の JAX import 分離（または `ygoenv` 側 `num_envs` 並列化）
- **該当**：`scripts/rl_env_worker.py:40`、`scripts/rl_parallel.py:105, 110-128`
- **現状**：エンジン専用の 32 プロセスが `artmage_entry` 経由で JAX/Flax を読み込み、**計 11〜12 GB のシステム RAM** を占有してスワップを誘発。10 セグメントごとのワーカー再起動コストも重い。
- **改善案**：
  - **短期（低コスト）**：`ygoenv`・`EnvPreprocess`・native ピン検査のみをロードする軽量エントリを分離し、ワーカーから JAX/Flax の import を外す（1 ワーカーあたり 400 MB → 数十 MB 想定、RAM 約 10 GB 削減）。
  - **中長期（根本解決）**：native 側の `benchmark_snapshot` を環境インデックス指定可能にし（または `UrgulaGuard`・配札検査を `obs/info` 参照または C++ 側へ移行）、`ygoenv.make(..., num_envs=32, num_threads=16)` の C++ ネイティブ並列へ戻す。これにより 32 プロセス・`pickle` IPC（`env_wait` 7〜11%）・ワーカー再起動をまとめて除去できる。

#### A-4. CPU 非同期評価（4 プロセス / 10 GB RAM）→ GPU バッチ評価（1 プロセス）
- **該当**：`experiments/elfnotes-rl-20261114/code/elf_train.py:609-725`、`config.json` の `async_eval`
- **現状**：`async_eval` は `platform="cpu"` の 4 プロセスで計 **10 GB RAM** を消費しつつ、1 プロセスあたり 1 局ずつ `B=1` で推論し、1 回の評価に延べ **600〜800 ワーカー秒（壁時計 180〜230 秒）**かかっている。一方 GPU 側は **VRAM 88 GB 空き**。
- **改善案**：
  - 評価ワーカーを **1 プロセス・GPU 上で 16〜32 局並列バッチ推論**（`rl_parallel.py` と同等のバッチ推論、`opening_test` も複数ケース並列化）に切り替える。
  - RAM を約 8〜9 GB 解放してスワップを完全に解消でき、評価時間も大幅短縮が見込める。
  - ※ 学習プロセスと GPU を共有するため、学習スループットへの影響（ROCm 上のコンテキスト競合や OOM 有無）を要実測。

#### A-5. `os.fsync()` 頻度削減と Rollout / Update オーバーラップ
- **該当**：`scripts/artmage_rl_backend_v2.py:81-85`、`scripts/rl_parallel.py:233-244, 350-453`
- **現状**：`append()` が毎行 `os.fsync()` するため、`minibatches.jsonl`・`windows.jsonl`・`episodes.jsonl` 等で **1 セグメント約 1,850 回**のディスク同期が発生（未計測ループ時間 11〜14.5% の一因）。また `update()` 中は 32 ワーカーが完全停止し、`env_wait` 中は GPU が待機している。
- **改善案**：
  - ログ書き込みはバッファリングし、`fsync` はセグメント終了時・チェックポイント保存時のみに限定する。
  - `rl_parallel.py` で 32 スロットを 16×2 グループ（ダブルバッファ）に分け、グループ A の `step` 実行中にグループ B の推論・更新を行うことで `env_wait` を隠蔽する。
  - `V.audit()` の numpy 処理（毎手 32 スロット分）もプロファイルして重い箇所をベクトル化・軽量化する。

---

### B. 計算効率＋サンプル効率を同時に上げる変更（本命）

#### B-1. PPO・Rehearsal 更新のバッチ化（`B=1` → `B=16〜32`）＋ `norm_adv=True` ＋ `update_epochs=2〜3`
- **該当**：`scripts/rl_parallel.py:224-248, 448-451`、`experiments/artmage-rl-training-20261112/code/rlt_train.py:485-502`、`rlt_model.py:24-26, 82-102`、`elf_train.py:297-328`
- **現状**：各スロットが独立に `W=128`（学習者約 64 手）で閉じ、`B=1, T<=16` の極小バッチで 4 回連続更新している。これが `update_step` 61〜71% 占有と `ppo_grad` の激しいノイズ（`0.05〜103`）の両方の主因。
- **改善案**：
  1. 全 32 スロットから閉じたチャンク（例：`T=32` 固定またはバケット長）を溜め、**`B=16` または `B=32` のバッチ（512〜1,024 手/ミニバッチ）**として `M.ppo_loss` に渡す（`fast_unroll` はすでに任意 `[T, B]` に対応済み：`fast_unroll.py:20`）。
  2. バッチ全体で Advantage 正規化（`norm_adv=True`）を有効化する。
  3. Rehearsal も `B=2` → `B=8〜16` に拡大する（1 更新あたりの時間増は小さい一方、デモ勾配分散が劇的に下がる）。
  4. バッチ化で更新時間が大幅短縮された余裕を使って、`update_epochs` を `1 → 2`（または `3`）にして **同じ対戦数から引き出す学習量を増やす**（KL 上限による early stop を付けると安全）。
- **注意点**：
  - バッチ化により 1 セグメントあたりの Adam 更新回数が変わる（例：1,150 回 → 70〜150 回）ため、`learning_rate`・`rehearsal_lambda`・`rehearsal_every` の再チューニングが必要。
  - `approx_kl` の非有限値（`ratio` オーバーフロー／ゼロ落ち）防止のため、`log_ratio = logp_a - old_logp_a` を直接使い `approx_kl = (ratio - 1.0) - log_ratio` に修正する（`jnp.log(jnp.exp(log_ratio))` を避ける）。

#### B-2. `bfloat16` 混合精度計算の導入
- **該当**：`experiments/elfnotes-rl-20261114/code/elf_train.py:40`、`ygoai/rl/jax/agent.py:593-594`、`experiments/card-expansion-20261119/code/compat/opponent_article_bc_common.py:46`
- **現状**：全層 `float32` + `jax_default_matmul_precision='highest'`。
- **改善案**：`RNNAgent(..., dtype=jnp.bfloat16, param_dtype=jnp.float32)` を検証する。`Actor`・`FiLMActor`・`Critic` の最終出力層は既に `agent.py` 側で `dtype=jnp.float32` 指定になっており、`param_dtype=float32` のためチェックポイント互換性も保てる。
- **検証**：まず単体ベンチマークで `B=1, 16, 32` における fp32 vs bf16 の速度差と logits 差・勾配差・数値安定性を計測する（ROCm JAX 0.11.1 + RDNA 3.5 で期待どおり高速化するか要実機確認）。

#### B-3. Rehearsal の再設計（初動崩壊と勾配衝突の根本対策）
- **該当**：`scripts/rl_speedup.py:45-71`、`experiments/elfnotes-rl-20261114/code/elf_train.py:230-239, 289-328`、`rlt_model.py:25, 105-152`
- **現状の問題**：
  - 均一サンプリングのため 53% が `reh_grad_w < 0.1` の空回り、22% が `>10〜1,415` のスパイク。
  - 合算後クリップで PPO と Rehearsal が互いを潰し合う。
  - 検証用ランダム手札・誘発受けの初動が RL 中に崩壊する（エルフ `281 → 108`、三幻魔 `63 → 5`）。
- **改善案（段階的に A/B 検証）**：
  1. **誤差優先サンプリング（Loss/Error-Prioritized Rehearsal）**：各デモ系列の直近 CE（または誤答手数）の EMA を持ち、`p_i ∝ (ce_i + ε)^α`（最低確率フロア付き）で抽出。既に完璧なデモへの空回りを減らし、崩れやすい誘発受け・難ルートを重点維持する。
  2. **PPO と Rehearsal の勾配分離クリップ（または PCGrad）**：`g_ppo` と `g_reh` を別々にノルム制限（例：`clip(g_ppo, c_ppo) + w * clip(g_reh, c_reh)`）し、Rehearsal スパイクが PPO 更新を消滅させないようにする。
  3. **KL アンカー（`rehearsal_kl`）の有効化**：`rlt_model.py:25` に未実装のまま残っている `rehearsal_kl` を使い、デモ局面または 1 ターン目自ターン局面で基準方策（Stage-1 後方策など）との KL 乖離にペナルティを課す。ハードラベル CE よりも未見分岐（検証ランダム手札）への汎化が壊れにくい。
  4. **局面別エントロピー係数**：1 ターン目・自ターン展開中の `ent_coef` を低く（例：`0.0〜0.002`）し、相手ターン・2 ターン目以降で `0.01` を維持する（長い 1 ターン目コンボがエントロピーボーナスで崩れる現象を抑える）。

#### B-4. Stage-1 模倣による対戦力崩壊の防止 & Critic ウォームアップ
- **該当**：`experiments/elfnotes-rl-20261114/code/elf_train.py:759-800`
- **現状**：Stage-1 で相手パス前提の 1 ターン目デモだけ 6,000 step 純模倣するため、2 ターン目以降の対戦力が大きく低下（0.25〜0.27）し、さらに **Critic は更新されないのに共有表現（Encoder/LSTM）だけ移動する**ため RL 序盤に壊れた価値推定で Actor を更新してしまう。
- **改善案**：
  1. Stage-1 に **変更前（採用版）モデルへの KL アンカー**（または過去実戦から採取した 2 ターン目以降・相手ターン局面の行動/価値蒸留バッファ）を少量混ぜ、実戦判断と Critic を壊さないようにする。
  2. RL 開始直後の 1〜2 セグメントは **Actor 勾配を止めて（または LR を 1/10 にして）Critic のみウォームアップ**してから本学習に入る。

#### B-5. 対戦相手の同時混合・PFSP・動的自己対戦・ミラー両席学習
- **該当**：`experiments/elfnotes-rl-20261114/code/elf_train.py:802-811`、`scripts/rl_parallel.py:254-285, 377-411`
- **現状**：
  - 1 セグメント（約 1,150 更新）まるごと 1 相手の固定ローテーションのため、セグメント間で評価勝率が大きく振動する。
  - `self` が弱い `start`（模倣直後）に固定され続ける。
  - ミラー戦（`self`）でも `frozen` 側（約 50% の判断）の軌跡を捨てている。
- **改善案**：
  1. **32 スロット内で全相手デッキを同時混合**（スロットごとに相手を割当。`act('frozen', ...)` を相手モデルごとにグルーピングしても `act_infer` は全体の 4% なので増加は僅少）。
  2. **PFSP（Prioritized Fictitious Self-Play）**：直近勝率に応じて相手配分を動的調整（勝率 30〜55% の伸び代が大きい相手や弱点対面を厚めに、既に 80% 近い相手を薄めに配分）。
  3. **動的自己対戦プール**：`self` を固定 `start` にせず、最新または過去の強チェックポイント群から引く。
  4. **ミラー両席学習**：最新自己対戦（対自分）の試合では seat 0 / 1 両方の軌跡を PPO 学習に使い、環境ステップ追加なしでデータ量を 2 倍にする。

#### B-6. 2 段階評価（早期打ち切り）
- **該当**：`experiments/elfnotes-rl-20261114/code/elf_train.py:669-685`
- **現状**：初動テストで下限割れが確定したチェックポイントにも毎回 `64ペア × 6デッキ = 768戦` を全部回している。
- **改善案**：第 1 段階として `opening_test` + 診断用の 16 ペアを先に回し、**初動合格（または推移確認上必要な基準）を満たした候補だけ残り 48 ペアを追加投入**する。

---

### C. 手本作成・アーキテクチャ・長期的なスケール改善

#### C-1. Critic 誘導 1 ターン目探索による自動デモ生成（Expert Iteration）＋失敗駆動 Active Mining
- **背景**：ランダム手札・誘発受けのデモを大量に人手／個別スクリプトで整備する工程が全体の律速になっている。
- **改善案**：
  - 1 ターン目終了（2 ターン目開始）までで打ち切る高速環境上で、現在の方策と**学習済み Critic `V(s_turn2)`**（＋妨害枚数等の軽量指標）を評価関数とした浅いビーム探索／MCTS を走らせ、高評価な展開・誘発受けルートを自動収集してデモ化する。
  - ランダム手札テストは、まず現行モデルで大量シード（例：1,000 手札）を流し、**失敗・着地崩れした手札だけ抽出して集中的に手本化・復習する（DAgger / Active Mining）**。

#### C-2. マルチデッキ共有バックボーン + デッキ別 LoRA / Adapter
- **背景**：`CAP=20000` により全デッキで語彙・モデル構造はすでに統一されているが、新デッキ追加や手本更新のたびに各デッキを独立に 6 時間ずつ学習し直している（リーグ学習）。
- **改善案**：共通のカード/盤面/履歴エンコーダ（＋汎用戦術知識）を共有し、デッキ固有の展開・判断を軽量なデッキ別 LoRA / Adapter（またはデッキ ID 条件付け）で表現する。対戦する 2 デッキの**両側を同時に更新**できるようになり、リーグ全体の総計算量と新デッキ適応コストを大幅に圧縮できる。

#### C-3. カードテキスト埋め込みによる `id_embed` 初期化 & 観測表現強化
- **カードテキスト事前埋め込み**：`id_embed (20001, 1024)` は新カード（三幻魔など）がゼロ近傍のランダム初期化（`agent.py:15`）。`assets/cards.cdb` の効果テキストから事前学習済みテキスト埋め込みを作成して初期化（または固定特徴＋学習残差）すれば、新規デッキ・新規相手カードへの立ち上がりが速くなる。
- **構造的特徴量**：`ChainHead` はチェーン先端 1 枚のみ入力（`opponent_article_bc_common.py:23-44`）。複数チェーン履歴の入力や、候補手 `f_actions` と盤面・墓地 `f_cards` の軽量 Cross-Attention は、誘発受け・素材選択・対象選択のサンプル効率改善候補（`experiments/card-ai-methods-20261206` の延長線上）。

---

## 5. 推奨する実施・検証フェーズ

| Phase | 対象施策 | 狙い | 最初の検証方法 |
|---|---|---|---|
| **Phase 1（等価高速化・省 RAM）** | A-1（`verify_saved` バッチ化）、A-2 のうち `zero_chunk` 除去、A-3 短期（`rl_env_worker` の JAX import 分離）、A-5（`fsync` 削減） | アルゴリズム無変更で RAM スワップ解消＋1 ランあたり約 30〜50 分の無駄削減 | 同一チェックポイントで `verify_saved` 出力一致確認、ワーカー RSS 実測、1 セグメントの壁時計比較 |
| **Phase 2（スループット本命）** | B-1（PPO `B=16〜32`・Rehearsal `B=8〜16` バッチ化、`norm_adv=True`、`update_epochs=2`）、B-2（`bf16` 混合精度）、A-4（GPU バッチ評価）、A-5（ダブルバッファ） | `update_step` 61〜71% ボトルネックの解消、単位時間あたり学習量の数倍化 | 1）単体 GPU ベンチ（`B=1` vs `B=16/32`、fp32 vs bf16、コンパイル時間と定常時間を分離計測）<br>2）10〜20 セグメントの短時間 A/B（同手数＆同壁時計で初動・勝率比較） |
| **Phase 3（初動維持・強さ本命）** | B-3（誤差優先 Rehearsal・勾配分離クリップ・KL アンカー・局面別エントロピー）、B-4（Stage-1 KL アンカー＆Critic ウォームアップ）、B-5（32 スロット相手同時混合・PFSP・動的 `self`・ミラー両席）、B-6（2 段階評価） | エルフ・三幻魔で起きている初動崩壊と Stage-1 後の対戦力急落を止め、到達勝率を引き上げる | 現在問題が顕在化しているエルフ（738 デモ）または三幻魔の短時間ラン（20〜30 セグメント）で A/B 比較 |
| **Phase 4（抜本スケール）** | A-3 本格（`ygoenv` 側 `num_envs` 並列化）、C-1（Critic 誘導 1 ターン目探索＋Active Mining）、C-2（共有バックボーン＋デッキ別 LoRA）、C-3（テキスト埋め込み初期化・表現強化） | 手本作成工数とリーグ全体学習時間の構造的削減 | 小規模プロトタイプ（1 デッキの未解決ランダム手札、または 2 デッキ同時学習）から段階導入 |

---

## 6. 根拠ファイル一覧

- 稼働中・直近ランのログと設定：
  - `experiments/four-deck-rl-20261129/run-elfnotes-handtraps-sb-20261213/{config.json,log.jsonl,segments/0010/minibatches.jsonl,segments/0010/windows.jsonl,segments/0010/episodes.jsonl}`
  - `experiments/sacred-beasts-ai-20261212/run-20261213/{config.json,log.jsonl}`
  - `experiments/artmage-ai-20261128/run-one-card-20261212/log.jsonl`、`experiments/artmage-ai-20261128/README.md`
  - `experiments/dracotail-ai-20261128/run-ppo-20261211/log.jsonl`
  - `experiments/lddm-ai-20261205/run-handtraps-20261210/log.jsonl`
- 現行の学習・並列化・高速化コード：
  - `experiments/elfnotes-rl-20261114/code/elf_train.py`
  - `experiments/artmage-ai-20261128/code/newdeck_rl.py`
  - `experiments/four-deck-rl-20261129/code/continuation_tol.py`
  - `scripts/rl_parallel.py`、`scripts/rl_env_worker.py`、`scripts/rl_speedup.py`、`scripts/artmage_rl_backend_v2.py`
  - `experiments/artmage-rl-training-20261112/code/{rlt_model.py,rlt_train.py}`
  - `experiments/artmage-speed-bench-20261113/code/fast_unroll.py`
- モデル・ベンチマーク・過去調査：
  - `experiments/artmage-autonomous-university-gpu-20261112/runtime/agent/ygoai/rl/jax/agent.py`
  - `experiments/card-expansion-20261119/code/compat/opponent_article_bc_common.py`
  - `experiments/card-expansion-20261119/tests/gpu-bench-report.json`
  - `docs/training-efficiency-review-2026-11-14.md`
  - `experiments/card-ai-methods-20261206/{README.md,TACTICAL.md}`
  - `experiments/league-20261209/{README.md,status.md}`
