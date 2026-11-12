# Artmage 自動学習・GPU版（大学PC、2026-11-12）

CPU版（`../artmage-autonomous-university-20261112/`）と同じ学習則・同じ開始モデル・同じ固定相手・同じseed計画を、
AMDの `rocm/jax` コンテナでGPU（Radeon 8060S, gfx1151）実行する運転。確認の経緯は
`../artmage-autonomous-university-20261112/preflight/gpu-feasibility.md`、全体の報告は
`../../docs/artmage-autonomous-university-setup-2026-11-12.md`。

| 項目 | 内容 |
| --- | --- |
| スクリプト | `../../scripts/artmage_continuous_v2.py`（controller）、`../../scripts/artmage_rl_backend_v2.py`（子ジョブ）。v1はCPU版の登録のまま変更しない |
| 設定 | `../../config/artmage-continuous-gpu.json`、試運転は `trial-config.json`（記録は `trial-runs/`） |
| コンテナ | `rocm/jax:rocm10.1.0_ubuntu24.04_py3.12_jax_release_0.11.1`（digest `9bd8fa61…`）。追加パッケージは `~/.local/opt/ygo-ai-univ/container-site/gpu-run`（一覧 `user-freeze.txt`） |
| エンジン | CPU版と同じソース・同じ修正をPython 3.12向けにビルド（`65ca84cd…`）。自宅nativeと12局全stepで一致（`preflight/equiv-production-py312.json`） |
| `code/` | CPU版の写し。`artmage_pins.py` はnative名をPythonの版から決める。`stubs/distrax.py` は未使用のdistraxの代用（触れると例外） |

## 実行の仕組み（CPU版との違い）

- 子ジョブは `bwrap` ではなく、ジョブごとのコンテナ `<unit>-<job id>` で動く。見える範囲は同じ：リポジトリは旧パスにも
  読み取り専用、書けるのは運転rootとcard DBの索引だけ、`code/`・`runtime/` は読み取り専用。conda環境も読み取り専用。
- 資源：コンテナにメモリ8 GiB（swapなし、実測の作業量は約2.5 GiB）、CPU 3、nice 10。controllerは別のsystemdユーザーユニット。
- 停止はコンテナごと（TERM→KILL）。開始時に残ったジョブコンテナを削除する。子ジョブのOSロックはCPU版と同じ。
- 各ジョブの前に、他のプロセスがGPU（KFD）を使っていれば待つ（運転時間に含める）。
- checkpointの保存検証は、重みのビット一致を追加したうえで、logits差0を含むCPU版と同じ条件。

## 試運転で確認したこと（`trial-runs/service-01`）

基準評価（8ペア＋展開13件）、学習区間（4,413判断、更新後の定常26判断/秒、初回コンパイル約250秒・2回目以降はキャッシュで約15秒）、
保存検証（重みビット一致・logits差0.0・optimizer・key・sampler一致）、コンテナkill時のcrash記録と再試行、定期評価、
通常停止（検証済み保存）、再開（直前のcheckpointと次の局番号から）、即時停止（コンテナ停止、残り0）。

## コマンド

```bash
cd /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai
python3 scripts/artmage_continuous_v2.py status --config config/artmage-continuous-gpu.json
python3 scripts/artmage_continuous_v2.py start --config config/artmage-continuous-gpu.json
python3 scripts/artmage_continuous_v2.py stop --config config/artmage-continuous-gpu.json
python3 scripts/artmage_continuous_v2.py stop --now --config config/artmage-continuous-gpu.json
python3 scripts/artmage_continuous_v2.py resume --config config/artmage-continuous-gpu.json
```

エンジンを使わないテスト：`~/.local/opt/ygo-ai-univ/env310/bin/python -B -m unittest tests.test_artmage_continuous_v2`
