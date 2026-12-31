# 開発基盤の引き継ぎ

Git、CI、Lint、オーケストレーション、資源管理の仕組みを扱う。学習方式や学習システム本体の変更は[学習基盤](training.md)と調整する。

## 2026-12-30　依頼の振り分け

- 対象は `d20e7f681` を基点とする `t3/orchestration-routing`。共有ツリーの PR 承認手順を引き継いだ。
- [作業指針](../../AGENTS.md) と [運用ルール第2節](../../ORCHESTRATION.md#routing) に、受付元の責任、継続案件と単発作業の分け方、担当内で判断できる範囲を記載した。
- 次の実案件で重複調査やユーザーによる伝言が発生したかを確認する。チャット間の自動転送機能は追加していない。

## 2026-12-31　ShellCheck と軽量ユニットテストの PR 実行

- `shell-lint.yml` は、PR で変わったシェルスクリプトだけを [lint_changed_shell.py](../../scripts/lint_changed_shell.py) で検査する。重大度は warning 以上。凍結控えと `experiments/` は対象外。
- `scripts/docker/train_container.sh` の未使用変数 `YDK`（SC2034）は既存の指摘として残る。このファイルを次に変更する PR で代入を消す。
- `unit-tests.yml` は [run_ci_tests.py](../../scripts/run_ci_tests.py) の一覧を実行する。`tests/test_*.py` を追加したら、`SUITE` か `NOT_IN_CI`（理由付き）に登録する。登録漏れと CI でのスキップは失敗になる。
