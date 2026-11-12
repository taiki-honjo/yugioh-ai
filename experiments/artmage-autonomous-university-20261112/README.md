# Artmage 自動学習（大学PC、2026-11-12）

引き継ぎ：[docs/claude-artmage-autonomous-training-context-2026-11-12.md](../../docs/claude-artmage-autonomous-training-context-2026-11-12.md)
準備の報告：[docs/artmage-autonomous-university-setup-2026-11-12.md](../../docs/artmage-autonomous-university-setup-2026-11-12.md)

この領域は今回専用。旧Artmage記録・Elfnotes本番・共通レジストリ・共有runtimeは読み取りだけで、変更しない。
学習ループからLLM・APIは呼ばない。本番採用・共通レジストリ更新は行わない（研究用bestは本番モデルではない）。

**現在の基本線はGPU版**（`../artmage-autonomous-university-gpu-20261112/`、操作は `python3 scripts/artmage.py status` など）。
このCPU版の運転は2026-11-12 19:49に通常停止した（latest `000012430-j0003`、12,430判断・380更新）。下のコマンドで再開もできる。

## 構成

| 場所 | 内容 |
| --- | --- |
| `../../scripts/artmage_continuous.py` | controller（標準ライブラリのみ）。register / start / status / stop / resume / run |
| `../../scripts/artmage_rl_backend.py` | 子ジョブ。`train`（1区間）と `evaluate`（固定相手と128戦＋展開13件） |
| `../../config/artmage-continuous.json` | root・Python・私有runtime・モデル・上限・資源・評価頻度 |
| `../../tests/test_artmage_continuous.py` | エンジンを使わない規則のテスト（終局分類・区間ループ・統計・seed・再試行） |
| `code/` | 私有の入口。`compat/` は旧モデルコードの写し（`article_witness.py` はruntimeの場所だけ変更、他は同一） |
| `runtime/` | 私有runtime（Gitに入れない）。`build_runtime.sh production` で再現。出所とハッシュは `runtime-manifest.json` |
| `runtime-patches/` | `ygopro.h` / `ygopro.cpp` の差分（引き分け報酬0、生の終局情報、テスト専用フック） |
| `dev/`, `preflight/summary.json` | 技術確認のスクリプトと結果（学習・評価の記録とは別） |
| `trial-config.json`, `trial-runs/` | 試運転の設定と記録（本運転とは別のroot・seed・ユニット） |
| `STOP` | `now` なら運転しない。start/resumeが明示的に外し、controllerは終了時に必ず`now`へ戻す |
| `registration.json`, `seeds.json` | 開始前に固定したコード・設定・モデル・native・seedのハッシュ |
| `state.json`, `STATUS.md` | phase、heartbeat、消費量（両側別）、latest/best、評価、停止理由 |
| `checkpoints/`, `jobs/`, `logs/` | 重み・ジョブ記録・ログ（Gitに入れない） |

## 実行の仕組み

- 子ジョブは `bwrap` の中で動く。`/` は読み取り専用、リポジトリは旧パス `/home/hatk8/projects/yugioh-ai` にも読み取り専用で見せる
  （旧記録の絶対パスとハッシュをそのまま使うため、旧ファイルを書き換えない）。書き込めるのは運転rootと、card DBのWAL索引の
  ディレクトリだけ。`code/` と `runtime/` は運転中も読み取り専用。
- 子ジョブは1つずつ。controllerがプロセスグループごと停止し、子ジョブ自身もroot単位のOSロックを持つ（残ったプロセスがあれば
  次のジョブは技術異常として運転を止める）。
- サービスは `systemd-run --user` の一時ユニット（Restart=no、ログオン時の自動開始なし）。MemoryMax 5G、swap 0、
  CPUQuota 300%、Nice 10。ユーザー `ubuntu` の linger を有効にした（ログアウト後もユーザーマネージャが残る）。
- デバイスはCPU（JAX 0.4.28 CPU版）。GPU（Radeon 8060S, gfx1151）はJAX 0.4.28/ROCm 6.0系の対象外で、途中で切り替えない。
- XLAのコンパイル結果は `tmp/jax-compilation-cache` に保存して再利用する（同じ実行ファイルを読み直すだけで結果は変わらない）。

## コマンド（試運転rootで実際に確認済み）

```bash
cd /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai
python3 scripts/artmage_continuous.py status            # 状態・残り上限・heartbeat
python3 scripts/artmage_continuous.py start             # 登録済みの運転を開始（サービス起動）
python3 scripts/artmage_continuous.py stop              # 通常停止：次のwindow境界で検証済みcheckpointを保存して終了
python3 scripts/artmage_continuous.py stop --now        # 即時停止：子プロセスを止める。latestは最後の検証済みcheckpoint
python3 scripts/artmage_continuous.py resume            # 停止後に最後の検証済みcheckpointから再開
```

技術異常で止まった後は、原因を確認してから `resume --acknowledge-error`。上限を使い切った運転は再開できない。
エンジンを使わない確認：

```bash
~/.local/opt/ygo-ai-univ/env310/bin/python -B -m unittest tests.test_artmage_continuous
```

私有runtimeの再ビルド（conda-forge環境 `~/.local/opt/ygo-ai-univ/env310`、GCC 11）：

```bash
experiments/artmage-autonomous-university-20261112/build_runtime.sh production
```
