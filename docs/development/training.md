# 学習基盤の引き継ぎ

[遊戯王AI｜学習基盤](t3-thread://v2/3d6256e8-4e79-4f37-93ee-d3c204e05b04/thread:mcp:48ddf0b2-c999-4c02-a599-025c082472bf:yugioh-split-20261221-13:1) ｜ [全体へ](../PROJECT_STATUS.md) ・ [モデル一覧](../MODEL_REGISTRY.md) ・ [共通方針](../DECISIONS.md)

## 2026-12-26 JST　後攻2ターン目の KL アンカー（opt-in、実装済み・独立レビュー前・学習では未使用）

第3ラウンドの[敗因分析](../../experiments/yummy-map40b-20261223/train_map40b/diag_r3_regression/report.md)を受けて、[rl_anchor.py](../../scripts/rl_anchor.py) に追加。全デッキ共通。
- **設定**: `"anchor": {..., "kl_coef_turn2_second": 0.1, "turn2_second_phases": "main"}`。キーなし・0 は従来とビット一致。`"all"` は後攻2ターン目全体。エントロピー係数は `ent_coef` のまま。ログに `ref_kl_turn2_second`・`turn2_second_steps` が増える。
- **判定**: `global_[4]==2`（通算ターン）かつ `[7]==1`（自分のターン）かつ `[5]` が 2（メイン1）か 8（メイン2）。実対局12局・1,932判断でエンジン内部の状態と不一致0（バトル中の内部ステップは観測では常に3）。
- **接続**: `elf_train.py` は無変更（sha256 `1032a2eb…`）。`elf_train.py` が渡さない新キーは、`rl_anchor` が呼び出し元の `CFG` から読む。`skip_ref_no_turn1` の判定は `elf_train.py` に直書きで後攻2ターン目を見落とすため、有効時だけ `rl_anchor` 側の判定に置き換える。`rl_speedup.py`・`train.py` も無変更。
- **検証**: [単体テスト](../../tests/test_rl_anchor_t2.py)（JAX の部分はコンテナ）と、実物の `ElfTrainer`＋B2/R3 モデルでの[確認](../../experiments/yummy-map40b-20261223/train_map40b/t2anchor/run_checks.sh)。変更前の控えは [v_pre_t2anchor](../../scripts/v_pre_t2anchor/README.txt)。
- **未決**: 学習での効果と係数（候補 0.05・0.1）、GPU での速度は未測定。参照の LSTM 状態は、チャンク先頭が2ターン目以降なら学習側の状態を使う（`own_state` は1ターン目まで）。

## 2026-12-22 JST　共通学習改善3機能の opt-in 実装と独立レビュー

低勝率デッキの「ゼロ信号の罠」と勾配衝突・エントロピー悪化への共通対策として、以下の3機能を opt-in で実装（未指定時は既存とビット一致）。
- **`opponent_sampling`**（[rl_speedup.py](../../scripts/rl_speedup.py) `OpponentSampler`、[elf_train.py](../../experiments/elfnotes-rl-20261114/code/elf_train.py)）：独立RNG (`TRAIN_SEED+31`) で配札RNG (`+7`) を汚さず、直近勝率 EMA の `w(1-w)` 重み＋下限保証と `self_prob` で相手を選択。
- **`ppo.split_grad_clip`**（[rl_speedup.py](../../scripts/rl_speedup.py) `make_update_step`）：`g_ppo` と `lam * g_reh` を個別にノルムクリップしてから合算（単一ソースのみ）。
- **`ppo.ent_coef`**（[elf_train.py](../../experiments/elfnotes-rl-20261114/code/elf_train.py)）：1ターン目以外のエントロピー係数を数値化・設定可能化（1ターン目はアンカー係数0を維持）。
- **検証**：CPU単体テスト [test_common_improvements.py](../../experiments/training-improvement-20261222/test_common_improvements.py) 全PASS。独立レビュー（`gpt-6.2-sol` high）で承認済み。ヤミー長時間延長（`imp-b2-long100-20261222`）で対外勝率 **4.6% → 13.5% (+8.98pt, 95%CI [+6.64, +11.33])** の大幅改善を実証。
- **追加の共通基盤（同日実装）**：
  - **③ 段階カリキュラム `TieredOpponents`**（[rl_speedup.py](../../scripts/rl_speedup.py)、[elf_train.py](../../experiments/elfnotes-rl-20261114/code/elf_train.py)、[opponent_tiers.py](../../scripts/opponent_tiers.py)）：`opponent_tiers` opt-in 実装、CPUテスト7件全PASS、独立レビュー（`gpt-6.2-sol` high）**承認**（残件なし）。ただしドラゴンテイル等で `start` が中間より強い例があるため、投入前に難易度順を実測確認する。
  - **② 反実仮想分岐学習パイプライン `cf/`**（[determinize.py](../../experiments/training-improvement-20261222/cf/determinize.py)、[cf_branch.py](../../experiments/training-improvement-20261222/cf/cf_branch.py)、[cf_search.py](../../experiments/training-improvement-20261222/cf/cf_search.py)、[cf_validate.py](../../experiments/training-improvement-20261222/cf/cf_validate.py)、[cf_cycle.py](../../experiments/training-improvement-20261222/cf/cf_cycle.py)）：Astra 監査指摘 4 点＋`K2=64` 化＋Sol 指摘の `search.params.mode` / `k2` 照合まで修正完了、コンテナ単体テスト **80 件全 PASS**。ヤミー 120 敗局実証（[pilot120_k64](../../experiments/training-improvement-20261222/cf/pilot120_k64/e2e_report.md)、所要 31 分、完全ゼロリーク＋`α=0.05/720`）で **3 本自動抽出・validate 3/3 OK・freeze（累積比率 0.56%、SHA256 独立照合一致）** まで完遂。
- **未決事項**：B2 方式および ③ の他デッキ（エルフェンノーツ等）での回帰確認、② の凍結 3 本（および今後抽出する新構築向け手本）を使った実戦 A/B 効果測定。

## 2026-12-22 JST　PPO・蒸留・速度検証

K=8 を標準とした経緯は[比較実験](../../experiments/training-ab-20261214/)と[レビュー](../../experiments/ppo-batch-review-20261214/)を参照。実行時は各 run の config を確認する。速度と対戦成績を別々に記録し、手本と評価手札の重複を検査する。
