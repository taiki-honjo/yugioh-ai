# 対戦エンジンの引き継ぎ

[遊戯王AI｜対戦エンジン](t3-thread://v2/3d6256e8-4e79-4f37-93ee-d3c204e05b04/thread:mcp:48ddf0b2-c999-4c02-a599-025c082472bf:yugioh-split-20261221-13:3) ｜ [全体へ](../PROJECT_STATUS.md) ・ [モデル一覧](../MODEL_REGISTRY.md) ・ [共通方針](../DECISIONS.md)

## 2026-12-22 JST　カード処理・ルール・再現テスト

[対戦処理](../../duel_arena/engine.py)と[スモークテスト](../../duel_arena/test_smoke.py)が入口。デッキ、seed、直前の操作、合法手、期待と実際の差を残し、AIの選択ミスと処理不具合を切り分ける。
