# 遊戯王AIの進捗と担当一覧

2026-12-22 01:09 JST に整理。普段の相談は [遊戯王AI｜統括](t3-thread://v2/3d6256e8-4e79-4f37-93ee-d3c204e05b04/thread:mcp:48ddf0b2-c999-4c02-a599-025c082472bf:yugioh-split-20261221-13:0) へ。過去の経緯は [現在の状況確認](t3-thread://v2/3d6256e8-4e79-4f37-93ee-d3c204e05b04/77adef81-d9c9-4838-ba52-27d301a33cb8) に残す。

[学習待ち](TRAINING_QUEUE.md) ・ [モデル一覧](MODEL_REGISTRY.md) ・ [共通方針](DECISIONS.md)

## 未決事項

- ヤミー（`Map40B`）の第 4 ラウンド最良 **`R4 s0040`（`001518235-s0040`）** を **新規未使用 2 シード（`1517+1617`）含む独立 4 シード（未見 3,072 戦）** で再確認し、**総合 1,813/3,072 (59.02%)［先攻 55.21% / 後攻 62.83%］**（vs `B2 s0060` 総合 **+2.41pt p=0.0067**・先攻 **+4.04pt p=0.0034**、`holdout 100/100`）と選択バイアスなしで再現。さらに **`R4 s0040` 先攻 346 敗戦の要因分析**（[diag_r4_first_seat/report.md](../experiments/yummy-map40b-20261223/train_map40b/diag_r4_first_seat/report.md)）で、最大ボトルネックが **T1 誘発受け（253/346 敗＝73%：増G・フワロス 0 ドロー止め不足＋単発誘発後の展開諦め）**、次いで T3 勝ち逃し・T2 重ね打ちであることを特定（T1＋重ね打ち禁止の実機介入だけで未見配牌 **+4.4〜+4.9pt**）。次は優先③（`demos_v3/` の T1 誘発受け改修＋T2/T3 手本追加）→ 第 5 ラウンド学習へ進む予定。`R4 s0040` のアリーナ採用は判断待ち。
- ガード穴塞ぎ（フェーズ 1：64/64 PASS）および **共通 `verify` 学習前ゲート（フェーズ 2-a〜2-d：Sol 承認・176/176 PASS）** は本稼働済み。現在 GPU・CPU とも待機中。
- 三幻魔は[手本の確認表](../experiments/auto-demo-sb-20261216/sacredbeasts/v2/review.md)で全20手札の確認完了（18手札を記録・2手札を除外）。
- アリーナの稼働状態は未確認。変更や再起動は行っていない。
- ガード穴塞ぎと共通 `verify` 学習前ゲートの設計を [guard-and-verify-design-2026-12-25.md](guard-and-verify-design-2026-12-25.md) に完了。学習システム側（独自ランチャー接続、GPU 学習 20G 試走、共通 `verify` 実装、Map40B の罠・速攻魔法残し 98 本の扱い）は統括チャット側で判断・実装待ち。

## 担当を開く

| チャット | 引き継ぎ | 内容 |
|---|---|---|
| 開発基盤 | [開発基盤](development/workflow.md) | Git・CI・Lint・オーケストレーション・資源管理 |
| [遊戯王AI｜学習基盤](t3-thread://v2/3d6256e8-4e79-4f37-93ee-d3c204e05b04/thread:mcp:48ddf0b2-c999-4c02-a599-025c082472bf:yugioh-split-20261221-13:1) | [学習基盤](development/training.md) | PPO・蒸留・速度検証 |
| [遊戯王AI｜アリーナ](t3-thread://v2/3d6256e8-4e79-4f37-93ee-d3c204e05b04/thread:mcp:48ddf0b2-c999-4c02-a599-025c082472bf:yugioh-split-20261221-13:2) | [アリーナ](development/arena.md) | 観戦・UI・モデル管理 |
| [遊戯王AI｜対戦エンジン](t3-thread://v2/3d6256e8-4e79-4f37-93ee-d3c204e05b04/thread:mcp:48ddf0b2-c999-4c02-a599-025c082472bf:yugioh-split-20261221-13:3) | [対戦エンジン](development/engine.md) | カード処理・ルール・再現テスト |
| [AI育成｜ヤミー](t3-thread://v2/3d6256e8-4e79-4f37-93ee-d3c204e05b04/thread:mcp:48ddf0b2-c999-4c02-a599-025c082472bf:yugioh-split-20261221-13:4) | [ヤミー](decks/yummy.md) | 先攻で妨害を構えた後の79敗が分析候補 |
| [AI育成｜ドラゴンテイル](t3-thread://v2/3d6256e8-4e79-4f37-93ee-d3c204e05b04/thread:mcp:48ddf0b2-c999-4c02-a599-025c082472bf:yugioh-split-20261221-13:5) | [ドラゴンテイル](decks/dracotail.md) | 先攻展開と局面別の悪手 |
| [AI育成｜道化](t3-thread://v2/3d6256e8-4e79-4f37-93ee-d3c204e05b04/thread:mcp:48ddf0b2-c999-4c02-a599-025c082472bf:yugioh-split-20261221-13:6) | [道化](decks/clown.md) | 対アルトメギア対策と実戦評価 |
| [AI育成｜エルフェンノーツ](t3-thread://v2/3d6256e8-4e79-4f37-93ee-d3c204e05b04/thread:mcp:48ddf0b2-c999-4c02-a599-025c082472bf:yugioh-split-20261221-13:7) | [エルフェンノーツ](decks/elfnotes.md) | K=8 長時間学習と手本の検証 |
| [AI育成｜アルトメギア](t3-thread://v2/3d6256e8-4e79-4f37-93ee-d3c204e05b04/thread:mcp:48ddf0b2-c999-4c02-a599-025c082472bf:yugioh-split-20261221-13:8) | [アルトメギア](decks/artmage.md) | 1枚初動の検証 |
| [AI育成｜光と闇ブラマジ](t3-thread://v2/3d6256e8-4e79-4f37-93ee-d3c204e05b04/thread:mcp:48ddf0b2-c999-4c02-a599-025c082472bf:yugioh-split-20261221-13:9) | [光と闇ブラマジ](decks/lddm.md) | 光と闇構築の対面別評価 |
| [AI育成｜三幻魔](t3-thread://v2/3d6256e8-4e79-4f37-93ee-d3c204e05b04/thread:mcp:48ddf0b2-c999-4c02-a599-025c082472bf:yugioh-split-20261221-13:10) | [三幻魔](decks/sacredbeasts.md) | 自動手本v2確認完了・18件検査合格 |
| [AI育成｜ウィッチクラフト](t3-thread://v2/3d6256e8-4e79-4f37-93ee-d3c204e05b04/thread:mcp:48ddf0b2-c999-4c02-a599-025c082472bf:yugioh-split-20261221-13:11) | [ウィッチクラフト](decks/witchcraft.md) | PPO打ち切り後の要因分析 |
| [AI育成｜閃刀姫](t3-thread://v2/3d6256e8-4e79-4f37-93ee-d3c204e05b04/thread:mcp:48ddf0b2-c999-4c02-a599-025c082472bf:yugioh-split-20261221-13:12) | [閃刀姫](decks/skystriker.md) | 既定の学習相手から除外 |
| [AI育成｜六花](t3-thread://v2/3d6256e8-4e79-4f37-93ee-d3c204e05b04/thread:mcp:753129a2-96f1-4bbd-98f9-9b24cd697a55:yugioh-add-rikka-vsk9-20261226:0) | [六花](decks/rikka.md) | PDF＋ミクシィア。先攻手本15本の再生一致、後手2局面で勝利確認。未学習 |
| [AI育成｜VSK9](t3-thread://v2/3d6256e8-4e79-4f37-93ee-d3c204e05b04/thread:mcp:753129a2-96f1-4bbd-98f9-9b24cd697a55:yugioh-add-rikka-vsk9-20261226:1) | [VSK9](decks/vsk9.md) | PDF＋ミクシィア。先攻手本15本の再生一致、後手2局面で勝利確認。未学習 |

統括への一括依頼も担当への直接相談も可能。受付元が[担当の選定と結果の取りまとめ](../ORCHESTRATION.md#routing)を行う。会話は自動同期されないため、継続時は担当資料と対象版を確認する。
