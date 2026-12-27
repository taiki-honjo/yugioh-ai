# Claudeへの引き継ぎ　遊戯王AIの学習効率と対戦力をどう検証するか

2026年12月14日　対象はエルフェンノーツ＋キラーチューン（`ElfnotesKewlTune`）。最初の実験で共通の学習処理を検証し、有効な変更だけ他デッキで再確認する。

## Claudeにそのまま渡せる依頼文

> この文書と、ここで参照しているローカルの設定・ログ・コードを読み、同じ学習時間で、初動を維持しながら実戦の勝率を高めるための実験計画をレビューしてください。優先候補は、苦手な展開の重点復習、並列で対戦する相手の組み合わせ、PPO更新のバッチ化です。
>
> まず、既存モデルで確認できる項目、短い動作確認で足りる項目、再学習が必要な項目を分けてください。次に、最初に試す変更を一つ選び、根拠、対象ファイル、変更前後の設定差、比較手順、必要時間の見積もり、採否の判断方法を日本語で提示してください。結果の読み違いや実装上の懸念があれば指摘してください。
>
> この依頼の範囲はレビューと計画作成です。既存の記録を保持し、ジョブの起動・停止・再開、コードや設定の変更、モデルの採用、アリーナへの反映は行いません。

## 1. 引き継ぎ時点の状態

作業場所は `/home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai`。ブランチは `artmage-autonomous-university`、調査時点の HEAD は `4bd19742c0266d40daae79c64429cb84ed1911c2`。12月の実験と学習処理の多くは未コミット。手元の作業ツリーを参照する。別環境では、リンク先の上記ルートを手元のリポジトリのパスに読み替える。

| 区別するもの | 場所と意味 |
| --- | --- |
| 採用版 | [採用記録][adopted] の `002906009-s0080`。12月12日に採用。今回の比較では347件で再評価した値を使う |
| 前回の学習 | `experiments/four-deck-rl-20261129/run-elfnotes-beta5-rl-20261213`。以下「前回」。[選定結果][best] は `001090309-s0030` |
| 今回の継続学習 | `experiments/four-deck-rl-20261129/run-elfnotes-beta5-rl-20261214b`。以下「今回」。[設定][cfg] の `start` は前回の `001090309-s0030`。重みのハッシュは今回の `checkpoints/start` と一致。比較実験の共通起点に推奨 |
| 今回の最終保存 | `checkpoints/001458634-s0040`。[保存検査][saved] は合格。初動の選定条件には未達。今回の `001096171-s0030` も前回の `s0030` とは別モデル |

**停止状況**　日本時間12月14日9時37分27秒に `elf-beta5-rl-20261214b.service` が終了コード143で停止。同じ時間帯に Docker が再起動した。直接の原因は未確定。[学習ログ][log] は第46区間まで完了し、[第47区間の記録][partial] は途中で終わっている。評価済みは第40区間まで。6時間を完走した結果として扱わない。後続の作業前に最新のジョブと保存先を再確認する。

### すでに実装されていること

- [12月13日の提案書][old] の後に [高速化の検証記録][speed] が追加された。32局並列、推論のバッチ化、軽量ワーカー、保存検証のバッチ化、ログ同期回数の削減、更新指標の一括取得は今回すでに有効。**推論の並列化とPPO更新のバッチ化は別の処理**。
- 前回の起点は採用版に手本の模倣を6,000回行い、実戦判断の維持に蒸留係数 β=5 を使ったモデル。今回は前回の第30区間の重みを読み、Adamを初期化し、追加模倣は0回。今回の設定の説明文に残る6,000回は実行回数に含めない。
- 自分が先攻の第1ターンで、行動の選択確率を基準モデルに近づける [KLペナルティ][anchor] は有効。参照先は**前回の開始時**の重みで、係数1、対象局面のエントロピー係数0。今回の開始時とは異なる。`self_opponent_update="best"` は学習相手の更新に使う。評価時のミラー相手は今回の開始時のまま。
- 現行は1区間ごとに相手を交代する。道化の一座、光と闇ブラック・マジシャン、アルトメギア、烙印ドラゴンテイル、三幻魔、ミラーの順。PPOの学習率は `1.5e-5`、4更新に1回、738系列から一様抽出した2系列を係数15で復習する。

## 2. 既存ログから確認できたこと

[採用版の同条件評価][baseeval] と今回の [開始時][start] から [第40区間][s40] までを再集計した。対戦相手の重みをそろえ、ミラーを除く5デッキそれぞれに対して同じ64シードで先後を入れ替えた。各モデル640戦がすべて自然決着し、引き分けは0件。

| モデル | 従来の初動 / 81 | ランダム初手 / 200 | 誘発受け / 66 | 計 / 347 | 対5デッキの勝数 / 640 | 勝率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 採用版の再評価 | 62 | 185 | 0 | 247 | 170 | 26.6% |
| 今回の開始時 | 68 | 186 | 47 | 301 | 238 | 37.2% |
| 第10区間 | 59 | 167 | 48 | 274 | 210 | 32.8% |
| 第20区間 | 60 | 178 | 45 | 283 | 211 | 33.0% |
| 第30区間 | 60 | 174 | 50 | 284 | 254 | 39.7% |
| 第40区間 | 61 | 180 | 53 | 294 | 260 | 40.6% |

**読み方**

- 現行の選定条件は「開始時の初動合格数から3件減まで許容し、その中でミラーを含む平均対戦スコアを最大化」。今回は下限298件。第40区間は誘発受けが6件増え、残りの合格が13件減り、下限に4件届かなかった。学習ログの `mean_score_rate` はミラーを含むため、第40区間は43.36%。表の対5デッキ勝率と区別する。`consider` は開始時のスコアを最良値に含めないため、実験内で最良に選ばれても開始時より強いとは限らない。
- 開始時から第40区間への勝率差は **+3.44ポイント**。同じシードの5デッキ分の先後10戦をまとめて差を取り、64シードを復元抽出した参考95%区間は **−0.47〜+7.34ポイント**（Python `random.Random(42)`、2万回）。固定評価を繰り返しているので、別シードでの再確認が必要。学習自体の乱数によるばらつきはこの区間に含まない。
- 初動別に見ると、ミクス＋獄神精の `mixed-mix-spirit` が開始時3/3、その後の全4回で0/3。第40区間ではバロネスとレコを含む別盤面に移った。灰流うららを受ける `ht-15` も全4回不合格。まず分岐を再生し、残る妨害やその後の勝率を確認する。盤面の違いだけで誤りと決めず、既存の合否規則を保持したまま補助評価する。

### 実験を優先する根拠

| 観測 | 根拠と解釈 |
| --- | --- |
| 未見の初手を別に評価する必要がある | [ランダム初手][hands] 200件と [誘発受け][ht] 66件で、同じケースIDの学習用・検証用の自分の初手が全件一致。カードIDを重複枚数込みで照合した。山札順などを変えて展開を再現できるかは測れる |
| 継続時に配札を広げる余地がある | 前回と今回の最初の30区間、ミラー除外で、今回4,544戦のうち3,227戦（71.0%）が前回と相手・`env_seed`・`learner_seat` の組み合わせで一致。`segments/*/episode-starts.jsonl` と区間ごとの相手を照合。途中の行動や勝敗まで一致するとは限らない |
| 復習時の勾配の大きさに偏りがある | 今回の第1〜40区間の `minibatches.jsonl` で復習11,528回。`reh_steps` で加重した手本上の行動一致率は99.89%。`reh_grad_weighted` が0.1未満は6,076回、10超は1,489回。勾配の大きさだけで手本の有用性は判定できない |
| 更新処理に短縮の余地がある | 初回を除く第2〜40区間で、準備・更新・結果取得の合計が3,403.66秒 / 5,484.19秒（62.1%）。第1〜40区間の1更新あたりの有効なPPO判断数の中央値は14。保存・評価まで含む総実時間とは分ける |
| 参照モデルの推論を省ける可能性がある | 第1〜40区間の46,112更新中35,552回（77.1%）が `turn1_steps=0`。現行の `with_ref` は対象局面がない場合も参照モデルを呼ぶ。77.1%は対象外の更新の割合であり、速度向上率は未測定 |

## 3. 実装後に必要なテスト

以下は前回のレビューで挙げた**提案**。件数、比率、時間は実験設計のたたき台で、効果はまだ測っていない。

| 施策 | 最初の確認 | 強さを判断する方法 |
| --- | --- | --- |
| 未見初手、誘発受け、盤面の機能評価 | 既存の採用版、今回の開始時、第40区間で評価 | 再学習不要。どの手札や妨害で差が出るか確認 |
| 対戦時だけの先読み | 同じ重みで有無を比較 | 再学習不要。勝率と1手の待ち時間を両方記録。探索結果を手本に使う段階では再学習 |
| 初動以外での参照計算の省略 | 同じ入力列で損失、勾配、更新後の重みとAdam状態、ログ項目、保存再読込を比較 | 等価性が確認できれば短い速度試験でよい。CPUで一致、GPUでは同じ設定を繰り返したときのばらつきも測る |
| 学習用乱数の分離 | 新しい配札の割合と固定評価の再現性を確認 | 重複の確認はログで可能。強さへの寄与は学習用乱数を変えた複数回の学習で検証 |
| 混合精度 | 数値の有限性、出力・勾配の差、速度、消費メモリを測る | 短い学習で安定性を確認。実用化前に通常精度と同じ対戦・初動評価を行う |
| 重点復習、相手の同時混合、PPO更新のバッチ化 | 下のB、C、Dを個別に試す | **それぞれ再学習してAと比較** |
| 苦手な相手と対戦する比率を上げる | Cで相手混合の効果を確認した後に別実験 | 再学習。苦手な相手の改善と、他の相手への悪化を同時に確認 |
| 敗戦からの手本生成、モデル構造の変更 | 手本の合法性・再現性・有用性、または新モデルの入出力と初期化を先に確認 | それぞれ独立して再学習。手本の追加効果とモデルの変更を分ける |

### 評価用の手札を先に分ける

1. 既存347件は、習得済みの展開を忘れていないか測るために固定する。従来81件、ランダム初手200件、誘発受け66件を個別に報告する。
2. 追加の候補は通常初手500件と誘発受け200件。まず少数で判定を確認する。手札はカードIDを枚数込みでソートした組で照合し、全学習用手本との重複を除く。過去の自由対戦で一度も出なかったとは保証できないため、「手本にない初手」と定義する。
3. 開発用と最終確認用の手札・乱数を先に分け、最終確認用を重点復習、手本探索、モデル選定に使わない。誘発受けでは、同じ初手で妨害なしの結果も取り、実際に誘発が発動したか、対象、続行できたかを記録する。発動機会がなかった試合は分ける。
4. 手本と異なる盤面は、相手ターンに実際に使えた妨害、残った手札、次の自ターンの展開、同じ条件からの対戦結果で確認する。合法な展開を一意の最善手とみなさず、展開できる手本が未確認の手札も別集計にする。

## 4. 最初の学習比較案

**推奨順は評価の整備 → AとB → CとD → E。** Bは現在の対戦収集やPPO更新方法を保ったまま、復習対象の選び方だけを比較しやすい。計算の省略を先に導入する場合は、等価性を確認し、全条件に同じ変更を適用する。

| 条件 | 変えること | 比較時に注意すること |
| --- | --- | --- |
| A　対照 | 今回の開始重み・設定を基に現行方式を実行 | 過去のログは参考。学習用の乱数や共通処理を変える場合は、新しい対照も同条件で実行する |
| B　重点復習 | 学習用手本の最近の誤答率や損失に応じて、苦手な系列の抽出確率を上げる | 全系列に最低確率を残す。係数15、頻度、2系列という量は固定。難しい手本が勾配を占有しないか確認。抽出確率や誤差履歴も保存・復元する |
| C　相手の同時混合 | 32局を相手別に割り当て、区間内で複数の相手と対戦 | ミラーを含む6デッキの対戦比率はAに合わせ、先後と実際の判断数を相手別に記録。苦手相手への増量は別実験。相手のモデル、デッキ、状態が局をまたいで混ざらないことを検査 |
| D　PPO更新のバッチ化 | 独立した複数局の学習系列をまとめて更新。小さなバッチから測る | 各系列のLSTM初期状態、終局、マスク、収集時の行動確率を保つ。更新回数と復習量が変わるので両方を記録。学習率調整、複数エポック、Advantage正規化、混合精度を同時に入れない |
| E　組み合わせ | 単独で効果が再現した変更だけを組み合わせる | Aと最良の単独案の両方を比較。複数変更の相互作用で初動が悪化しないか確認 |

以前の復習配分案は「失敗しやすい展開40%、誘発受け30%、新規展開20%、既習維持10%」。分類が重複し、新規手本がない時期もある。最初のBは**同じ738系列の抽出方法だけ**を変え、この固定配分は後で別候補として扱う。

### 比較条件と判定

- **起点をそろえる。** A〜Eは今回の `checkpoints/start` 相当の重み、同じAdam初期化、追加模倣0回、同じ参照モデル・手本・環境・相手の重みから開始。学習中の自己対戦相手の更新規則もそろえる。評価のミラー相手は全条件で固定する。
- **乱数を分ける。** 現行の `seed=20261813` から配札は `+7`、評価は `+99` で生成される。単に `seed` を変えると評価まで変わる。新しい学習用の乱数列はA〜Eで共有し、評価用の配札一覧を独立して保存する。相手混合で試合順が変わる場合は、相手・先後ごとに配札を割り当てる。
- **比較予算をそろえる。** 短い動作確認の後、各条件30〜40区間を目安に10区間ごとに測定する。今回は第40区間までの累計で両者が1,458,634回行動し、各区間の所要時間の合計は約94分。設定上の32,768回は1区間の目安。実際の行動数と保存・評価を含む経過時間の両方を記録し、行動数をそろえた比較と時間をそろえた比較を行う。
- **結果を読み分ける。** 現行の初動下限とミラー込み選定規則を保持する。加えてミラーを除く5デッキに対する先後別の勝敗、手本にない初手、誘発発動後の続行、毎秒の判断数を報告する。引き分けはスコア0.5、勝率では勝ちに含めない。異常終了は先後ペア単位で除外し件数を示す。
- **長時間学習へ進む目安。** 初動を保ち、同じ時間で勝率が伸びるか、同等の強さへ短時間で到達するかを確認する。最良の一点に加え、事前に決めた時点の結果も比較する。差が小さい場合は結論を保留し、有望案は別の学習乱数と未使用の評価用配札で再確認してから6時間以上の実験を検討する。実験内の最良判定とユーザーによる本採用は別に扱う。

## 5. コードを読む順番

| 目的 | 確認する場所 |
| --- | --- |
| 実行環境と入口 | [三幻魔対応の実行環境][docker]、[継続学習の入口][entry]。実行時に作業ディレクトリが変わるので、将来の検証では新規の実験先を絶対パスで指定する |
| Bと評価 | [elf_train.py][train] の `load_demos`、`DemoSampler`、`sampler_state`、`restore_sampler`、`update_deferred`、`opening_test`、`consider`、`run_eval`。現行設定は `deferred_metrics=true` |
| 初手と誘発 | [実戦の1ターン目を記録する処理][real] と [誘発を発動させる試験][disrupt]。既存の固定初手や相手、ケース選択の前提を確認して再利用する |
| CとD | [並列収集][parallel] の `start`、`act`、`close` と学習側の `set_opponent`。現在は区間単位で相手を設定し、各局の収集窓が閉じるたびに個別に更新する |
| Dと高速化 | [学習系列の作成][chunks] の `close_window` と `chunk_arrays`、[PPO損失][loss]、[初動の損失][anchor]、[更新と保存検査][speedcode]。`norm_adv` や `update_epochs` は設定キーだけで動作すると仮定せず、実行経路を確認する |
| 保存と評価 | [共通処理][backend] の `save_checkpoint`、`pair_summary`、[同条件の再評価例][same]。再評価例のミラーは別の固定モデルなので比較時に確認する |

実装に進む際は既存ラン、採用記録、アリーナをそのまま残す。各条件の設定差、モデルと手本の識別情報、実行時間、評価結果、未解決事項を別の実験先に記録する。

[adopted]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/experiments/elfnotes-rl-20261114/ADOPTED.json
[best]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/experiments/four-deck-rl-20261129/run-elfnotes-beta5-rl-20261213/best.json
[cfg]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/experiments/four-deck-rl-20261129/run-elfnotes-beta5-rl-20261214b/config.json
[saved]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/experiments/four-deck-rl-20261129/run-elfnotes-beta5-rl-20261214b/checkpoints/001458634-s0040/manifest.json
[log]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/experiments/four-deck-rl-20261129/run-elfnotes-beta5-rl-20261214b/log.jsonl
[partial]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/experiments/four-deck-rl-20261129/run-elfnotes-beta5-rl-20261214b/segments/0047/progress.json
[old]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/docs/claude-training-efficiency-proposals-2026-12-13.md
[speed]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/experiments/training-speedup-20261213/README.md
[anchor]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/scripts/rl_anchor.py
[baseeval]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/experiments/training-speedup-20261213/eval-same/evals/adopted-s0080.json
[start]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/experiments/four-deck-rl-20261129/run-elfnotes-beta5-rl-20261214b/evals/start.json
[s40]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/experiments/four-deck-rl-20261129/run-elfnotes-beta5-rl-20261214b/evals/001458634-s0040.json
[hands]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/experiments/four-deck-rl-20261129/code/elf_random_hand_demos.py
[ht]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/experiments/four-deck-rl-20261129/code/elf_ht_demos.py
[docker]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/experiments/four-deck-rl-20261129/code/docker-sb.sh
[entry]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/experiments/four-deck-rl-20261129/code/continuation_tol.py
[train]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/experiments/elfnotes-rl-20261114/code/elf_train.py
[real]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/experiments/four-deck-rl-20261129/code/elf_real_turn1.py
[disrupt]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/experiments/four-deck-rl-20261129/code/elf_opening_disrupted.py
[parallel]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/scripts/rl_parallel.py
[chunks]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/experiments/artmage-rl-training-20261112/code/rlt_train.py
[loss]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/experiments/artmage-rl-training-20261112/code/rlt_model.py
[speedcode]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/scripts/rl_speedup.py
[backend]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/scripts/artmage_rl_backend_v2.py
[same]: /home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/experiments/training-speedup-20261213/code/eval_same.py
