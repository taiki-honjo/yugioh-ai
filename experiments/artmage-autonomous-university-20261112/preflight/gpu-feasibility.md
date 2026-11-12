# GPU（Radeon 8060S, gfx1151）で学習できるかの確認（2026-11-12）

本運転（CPU）には触れず、別のPython環境で確認した。学習・評価の記録には含めない。

## 環境

- `~/.local/opt/ygo-ai-univ/gpu312`：システムのPython 3.12、jax / jaxlib 0.9.2、jax-rocm7-plugin / pjrt 0.9.2（システムのROCm 7.2.3を使用）、
  flax 0.12.6、optax 0.2.9、numpy 2.2.6。
- モデル定義は `dev/gpu_shim/`（エンジンを読み込まない写し。`distrax` は未使用のため空の代用）。`rlt_model.py` は旧実験のまま。
- 本運転と同じbwrapのサンドボックス内で実行した。GPU（`/dev/kfd`）はサンドボックス内からも使える
  （準備時に「サンドボックスからGPUが見えない」と説明したのは誤りだった）。

## 結果

| 処理 | GPU | CPU（本運転） |
| --- | --- | --- |
| 推論1判断 | 約1.0 ms | 約5〜6.6 ms |
| PPO chunkの順伝播 / 復習batchの順伝播 | 23 ms / 111 ms | — |
| PPOの勾配（`--xla_gpu_enable_command_buffer=` が必要） | 108 ms | — |
| 復習の勾配（VJP）・更新1回全体 | **実行中にセグメンテーション違反** | 約8.1秒 |

- 順伝播のlogitsはCPU（JAX 0.4.28）と最大差3.8e-5、20 stepのargmaxはすべて一致。
- 復習系列（2系列×115 step）の逆伝播は、コンパイル後の実行中にGPUカーネルで落ちる。試したXLAフラグ：
  Tritonのgemm・block-level rewriter・heroless/multi-output fusionの無効化、command bufferの無効化、autotune 0、hipBLASLtの無効化。
  どれでも解消しなかった（PPO勾配だけはcommand buffer無効化で動く）。
- 更新が学習時間の約95%を占めるため、推論だけGPUにしても速くならない。

### 結論（pipのJAX 0.9.2）

JAX 0.9.2 ROCm＋システムのROCm 7.2.3では、このGPUで学習の更新を実行できない。

## AMDの `rocm/jax` コンテナ（ROCm 10.1、JAX 0.11.1、Python 3.12）

`rocm/jax:rocm10.1.0_ubuntu24.04_py3.12_jax_release_0.11.1`（26.5 GB）。追加はflax 0.12.12・optax 0.2.9・chex・msgpack
（コンテナ外の `~/.local/opt/ygo-ai-univ/container-site/r101-j0111`）。リポジトリは旧パスへ読み取り専用で接続、出力は
`preflight/container-r101-j0111/` のみ。`dev/container_probe.sh` で実行。XLAの特別なフラグは不要。

| 処理 | コンテナのGPU | CPU（本運転） |
| --- | --- | --- |
| 推論1判断 | 1.2 ms | 6.6 ms |
| PPO勾配 / 復習VJP | 0.10 s / 0.51 s | — |
| **更新1回全体（旧rlt_modelのまま）** | **1.00 s**（8回とも0.99〜1.01 s） | 8.1〜8.2 s |
| 初回コンパイル | 62 s | 約200 s |

数値：同じ入力で8回続けて更新した後のパラメータ変化は、CPUとのcosine 0.9999998、差のノルム8.4e-6（変化量0.094に対して）。
loss・復習CE・勾配ノルムは5桁一致。順伝播のlogits差は最大3.8e-5、argmaxは20/20一致。

### 結論

コンテナのROCm 10.1・JAX 0.11.1なら、このGPUで同じ学習則の更新が約8倍速く動く。本運転に使うには、
ゲームエンジン（native）をPython 3.12向けに再ビルドして同等性を確認し、子ジョブをbwrapではなくコンテナで動かす
（資源上限・停止処理をdocker側で与える）実装と試運転が必要。デバイスが変わるので、新しい運転として登録し直す。

ログ：`device-gpu.log`、`probe-*.log`、`device-cpu.json`（Gitには入れない）。
