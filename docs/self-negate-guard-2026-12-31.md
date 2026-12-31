# 自陣無効化ガードの設計（全デッキ共通、2026-12-31）

自分の発動に自分の無効をチェーンして打ち消す手を、対局中の選択肢から外す仕組み。**既定は無効**で、環境変数で有効にする。

- 本体: [scripts/self_negate_guard.py](../scripts/self_negate_guard.py)
- テスト: [tests/test_self_negate_guard.py](../tests/test_self_negate_guard.py)
- 判定の元: [scripts/disruption_audit.py](../scripts/disruption_audit.py)（[監査の報告](disruption-audit-2026-12-30.md)）

状態: 実装と単体検証まで。独立レビュー、実エンジンでの動作確認、勝率への影響の測定は未実施。学習・モデル・アリーナは変更していない。

## 1. 判定

監査とガードは同じ関数 `disruption_audit.self_negate_mode()` を使う。外すのは、次をすべて満たす手だけ。

1. チェーンの一番上が、選択中の席の発動である
2. その発動・効果を無効にする効果である（監査の `is_link_negator`）
3. 文面上、無効以外の有利効果がない（監査の `mode` が空）
4. パス（`Cancel`）が選択肢にある

| 許可する例外 | 扱い |
|---|---|
| ドラグーン③、リンドブルム、クリスタルウィング、レトログラード（76587747）など | 追加効果あり（`mode='benefit'`。Ｘ素材化も `素材` で検出） |
| 無死虫団の補給兵（23738096） | 相手の発動にチェーンしたときだけ無効にするので、無効札と数えない |
| 相手がチェーンを重ねた後 | 一番上が相手の発動なので対象外 |
| 強制発動 | パスがなければ、ほかの手があっても何も外さない |

4 により、外した後も必ずパスが残る。日本語のカード DB がないと追加効果を判定できないので、DB 欠如や英語版 DB 指定時は起動時に例外で止める。

### 監査側の変更

- 自爆無効の条件を `self_negate_mode()` として公開した。条件は同じ。
- **追加効果の判定漏れを直した。** 従来は「その発動を無効にし、～アップする」という書き方と、明示の表（`LINK_NEGATORS`）にあるカードを拾えなかった。クリスタルウィング、青眼の究極霊竜、マジシャンズ・コンビネーションなどが「追加効果なし」になり、そのままガードに使うと正当な手まで外す。
- 影響: R5 の 1,536 局で検出は 262 件のまま、1 件だけ `mode` が空から `benefit` に変わった（エルフェンノーツのクリスタルウィング）。監査報告 3.1 の「エルフェンノーツの自爆無効 1」がこれに当たる。

## 2. 手の選び直し

選んだ手が外す対象のときだけ選び直す。それ以外の手は変えない。

| 場面 | 選び直し方 |
|---|---|
| 学習のサンプリング | 残りの手の確率分布から選ぶ。乱数は配牌シードと手数から作り、既存の乱数列を消費しない |
| 評価・アリーナ（最大値） | 残りで logits が最大の手 |
| logits がない・有限でない | パス |

学習では、差し替えた手を位置アダプタと同じ `controlled=True` にし、PPO の損失から外す。実際に打った手と記録した確率がずれるためである。
このため**ガードは悪手を打たせないだけで、モデルに「打つな」とは教えない**。モデル自体を直すには、監査報告 5 節の手本が要る。

## 3. 有効にする方法

| `YGO_SELF_NEGATE_GUARD` | 対象 |
|---|---|
| なし・空・`0`・`off` | 無効（従来どおり） |
| `learner` | 学習側の手。評価では `candidate` の手 |
| `all` | 相手役の手も含む |

これ以外の値は例外で止まる。有効なときは `SELF_NEGATE_GUARD scope=... cdb=...` を 1 回出力する。

### 学習・評価

接続済み。`elf_train.py` の変更は要らない。`PASS_ENV` は既定値を置き換えるので、元の 3 つも書く。

```bash
YGO_SELF_NEGATE_GUARD=learner PASS_ENV="BENCH_WINDOWS BENCH_IMIT ELF_DECKS_DIR YGO_SELF_NEGATE_GUARD" \
  WORK=... scripts/docker/train_container.sh ...
```

| 接続点 | 記録 |
|---|---|
| `rl_parallel.make_collect_segment`（並列の自己対局） | `counts` の `self_negate_guard_learner` / `_frozen`。有効時は `V.battle` も自動で `wrap_battle` 接続 |
| `self_negate_guard.wrap_battle`（評価対局ラッパー） | `artmage_rl_backend_v2.py` 本体を改変せず（`artmage_continuous_v2` の登録ハッシュを維持）、結果に `self_negate_guard`（対象と差し替え回数）を記録 |
| `self_negate_guard.make_safe_ppo_loss` / `rl_anchor.make_ppo_loss` | `rlt_model.py` 本体の固定ハッシュ（`OLD_CODE_SHA`）を保ったまま、`mask == 0` 行の `log_ratio` を `exp` 前に 0 へマスクし、差し替え行の大きな対数確率差で KL・勾配が `NaN` になるのを防止 |

- 評価の `MemPolicy` は logits を残さないので、差し替え先はパスになる。
- `elf_train.opening_test` と各実験の `play_policy` は `battle` を通らないので、ガードは効かない。必要なら手を選んだ直後に `idx = guard.choose(snap, idx, logits)` を足す。
- ガードありとなしの成績は条件が違う。比較するときは両方のモデルで設定をそろえ、有無を明記する。

### アリーナ

`duel_arena/` は今回の編集範囲外なので、**未接続**。次の差分で接続できる（この版への `git apply --check` と構文だけ確認した）。
AI の手と推奨手が変わり、人間の手は制限しない。アリーナでは `learner` と `all` の区別がなく、両席に効く。適用後は、利用状況を確認してからの再起動が要る。

```diff
diff --git a/duel_arena/engine.py b/duel_arena/engine.py
index 5262f08..8abddf2 100644
--- a/duel_arena/engine.py
+++ b/duel_arena/engine.py
@@ -86,6 +86,12 @@ from ygoai.rl.jax.agent import ModelArgs, RNNAgent  # noqa: E402
 from ygoai.rl.utils import EnvPreprocess  # noqa: E402
 from ygoai.utils import init_ygopro  # noqa: E402
 
+# YGO_SELF_NEGATE_GUARD=learner|all: the AI never negates its own chain link for nothing (docs/self-negate-guard-2026-12-31.md)
+sys.path.append(str(REPO_ROOT / "scripts"))
+import self_negate_guard  # noqa: E402
+
+SELF_NEGATE_GUARD = self_negate_guard.from_env()
+
 # Load PositionDecision from evaluation/all-deck-position-20261109/code/battle_position.py
 _bp_spec = importlib.util.spec_from_file_location("arena_battle_position", str(BATTLE_POSITION_PY))
 _bp_mod = importlib.util.module_from_spec(_bp_spec)
@@ -637,6 +643,11 @@ class DuelSession:
                 adapter_note = self.pos_adapters[tp].events[-1]["reason"]
             recommended_idx = int(chosen)
 
+        if SELF_NEGATE_GUARD is not None and n_legal > 0:
+            allowed = SELF_NEGATE_GUARD.choose(self.snapshot, recommended_idx, valid_logits)
+            if allowed != recommended_idx:
+                recommended_idx, adapter_note = allowed, "自分の発動を無効にする手を避けた"
+
         if not eval_valid:
             v_tp = 0.0
         v_p0 = float(v_tp if tp == 0 else -v_tp)
diff --git a/duel_arena/run_arena.sh b/duel_arena/run_arena.sh
index e7f789d..ad5fe5b 100755
--- a/duel_arena/run_arena.sh
+++ b/duel_arena/run_arena.sh
@@ -104,6 +104,7 @@ exec docker run --rm "${TTY_ARGS[@]}" \
   -e OMP_NUM_THREADS=2 \
   -e OPENBLAS_NUM_THREADS=2 \
   -e MALLOC_ARENA_MAX=2 \
+  -e YGO_SELF_NEGATE_GUARD \
   -e PYTHONUSERBASE="$USERBASE" \
   -v "$REPO_ROOT:$REPO_ROOT:ro" \
   -v "$SCRIPT_DIR:$SCRIPT_DIR:rw" \
```

## 4. 実測

### 実カード DB（`?immutable=1`）

自分のフワロスがチェーンの一番上にあるときの判定。

| カード | 自分の発動へ | 相手の発動へ | パス不可 |
|---|---|---|---|
| 虹光の宣告者 79606837（②） | 外す | 許可 | 許可 |
| 灰流うらら 14558127 | 外す | 許可 | 許可 |
| 屋敷わらし 73642296 | 外す | 許可 | 許可 |
| ドラグーン 37818794（③） | 許可（`benefit`） | 許可 | 許可 |
| 無死虫団の補給兵 23738096（①） | 許可（対象外） | 許可 | 許可 |

### R5 の記録 1,536 局

監査報告 3.1 と同じ記録の全判断 327,211 手にガードを当てた。記録を読んだだけで、対局はやり直していない。

- 差し替えになる手は 86（LDDM 44、ヤミー 24、ドラゴンテイル 14、道化 4）。監査の `self_negate`（`mode` が空）との**不一致は 0**。
- `benefit` で許可した手は 10。
- ヤミーの 24 手を確率の高い順に選び直すと、21 手がパス、3 手が別の発動になる。
- 相手役は選択肢の記録がないので、パスがあるとみなした。強制発動の例外が働く局面はヤミー側の記録に 0 件で、単体テストでだけ確かめた。

## 5. 限界と残る判断

- 勝率への影響は未測定。採用前に、同じ配牌でガードの有無を比べる。
- 実エンジンを使った学習・評価・アリーナでの動作は未確認。接続点は、偽のエンジンとモデルで 3 か所とも確かめた。
- コストや誘発の利点は見ない。たとえば虹光を墓地へ送って③のサーチを狙う手や、LP を減らすための神の宣告も外す。
- 不利な自分の強制効果を、あえて自分で無効にする手も外す。
- `artmage_rl_backend_v2.py` のハッシュが変わるので、`artmage_continuous_v2.py` に登録済みの旧実行は、この版では「code changed after registration」となり再開できない。

## 6. 再現

```bash
python3 -m unittest tests/test_self_negate_guard.py tests/test_disruption_audit.py
```

接続点の 3 件は numpy と jax が要り、ホスト標準の Python では飛ばされる。次で実行できる。

```bash
JAX_PLATFORMS=cpu /home/ubuntu/.local/opt/ygo-ai-univ/gpu312/bin/python -m unittest tests/test_self_negate_guard.py
```
