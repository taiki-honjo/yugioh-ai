# 学習前の手本の検査（verify）

手本と評価セットを、学習を始める前に機械で確かめる。設計は [docs/guard-and-verify-design-2026-12-25.md](../../docs/guard-and-verify-design-2026-12-25.md)。
いまあるのは項目 1〜3 と例外ファイルだけ。項目 4（再生）と起動前の照合 `gate.py` は未実装で、**学習の起動はまだ止めない**。

| 項目 | 内容 |
|---:|---|
| 1 | 評価用の手札（`heldout`）と、評価対局のシードが学習側に混ざっていない |
| 2 | 手札誘発をモンスターとしてセットする手を教えていない（全ターン、`loss > 0` の手だけ） |
| 3 | 先攻 1 ターン目に End を選んだ時点で、エンジンが罠・速攻魔法の Set を提示していない |

## 使い方

```bash
# 手本フォルダだけ（項目 2・3）。標準ライブラリだけで動くので、ホストでもよい
python3 -B scripts/verify/verify.py demos <手本フォルダ> --deck Map40B --report-only --out <結果.json>
# 学習設定 1 件（項目 1〜3）。--entry は jax とエンジンが要るので学習用コンテナで実行する
WORK=<実験フォルダ> NAME=verify CPUS=4 MEM=<必要量> scripts/docker/train_container.sh \
  "$PWD/scripts/verify/verify.py" run <run-dir> --entry <train.py> [--only 1,2,3] [--report-only]
# 例外ファイルだけ
python3 -I scripts/verify/policy_loader.py [<デッキ> ...]
```

| 出力 | 場所 |
|---|---|
| `run` | `<run-dir>/verify.json` |
| `demos` | `verification/demo-sets/<digest>.json`。`--out` で変更できる（コンテナから書けるのは `WORK` の中だけ） |
| `--report-only` | 検査証は作らない。`--out` を付けたときだけ、`"report_only": true` の結果を書く |

- `run` は `--entry` がなくても動くが、学習器が実際に読む列と照合できないので、合格にはならない（1 か 3）。
- `--entry` は入口を読み込んで `T.load_demos()` を呼ぶ。`T.main()` とログの書き込みは止めるので、学習は始まらない。
  全列をメモリに載せる（Map40B の基本手本だけで配列が約 2.6 GiB）。`MEM` はその分を見込む。

## 終了コード

| コード | 意味 |
|---:|---|
| 0 | 合格 |
| 1 | 違反あり（検査できない手本が同時にあっても 1） |
| 2 | 引数・設定・例外ファイルの誤り。例外の期限切れもここ |
| 3 | 検査できない（記録不足、未対応の形式、入口を読み込めない、`--entry` なし） |

## 例外ファイル `policy/`

`common.json` は全デッキ共通（手札誘発の一覧、`gate.py` 用の `gpu_tools`）、`<デッキ>.json` はデッキ別。書き方は既存のファイルに合わせる。
誤字や知らない項目も終了コード 2 で止める。

- `eval_sets`：評価セットの役割。`heldout` は未知の手札で、学習側との重複は 0 件（例外なし）。`recall` は手本の再現テストで、重複数だけを残す。
  登録のない評価セットは `heldout` とみなす。指定は次の 3 種類。
  - `path` + `split`：手本フォルダの `<split>-index.json`
  - `path` + `key`：手札の一覧の JSON（`splits.final` のように項目をたどる）
  - `entry_attr`：学習入口の変数（`CASES` など。`--entry` のときだけ調べる）
- `eval_seeds`：独立シード評価の config の `seed` と対局の組数。評価は `seed + 99` から配牌シードを引くので、その値も合わせて調べる。
- `rule_exceptions`：デッキの方針として正しいもの。項目 2・3、カード単位。`review_on` が必須。
- `case_waivers`：直すまでの一時的な許可。項目 2〜4、手本 1 本ずつ。`observations.npz` の sha256 と、承認日から 30 日以内の期限が必須。

誤検知は例外で隠さず、規則を直して `tests/test_verify.py` にその局面を足す。

テスト：`python3 -B -m unittest tests.test_verify`（Docker・GPU 不要）
