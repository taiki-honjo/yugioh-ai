# 六花の引き継ぎ

[AI育成｜六花](t3-thread://v2/3d6256e8-4e79-4f37-93ee-d3c204e05b04/thread:mcp:753129a2-96f1-4bbd-98f9-9b24cd697a55:yugioh-add-rikka-vsk9-20261226:0) ｜ [全体へ](../PROJECT_STATUS.md) ・ [モデル一覧](../MODEL_REGISTRY.md) ・ [共通方針](../DECISIONS.md)

## 2026-12-26　捕食六花の手本

[展開記事](https://note.com/gupta_ffffff/n/nf4f8a44192b5)の17本を[操作仕様](https://duel-simulator.miyauchidp.dev/llms.txt)に沿って確認した。共有画面の読込データから操作を取得し、5種類の画像を識別した。画像には別構築がある。使用デッキはユーザー提供PDFのメイン40枚（モンスター24、魔法12、罠4）とEX14枚に昏淆するミクシィア（80843006）を追加した[六花デッキ](../../experiments/rikka-openings-20261226/decks/Rikka.ydk)。全種のDBとLuaを照合した。

[手本索引](../../experiments/rikka-openings-20261226/demos/train-index.json)には先攻15例、本人の選択1,637行を収録。各フォルダに record.json と observations.npz がある。乱数シード1。初手の残りは無限泡影、灰流うらら、フワロス、幽鬼うさぎの順に補った。相手は通常パス。13、14はドロール、15は相手のデッキと手札の一部を差し替えグリフォーから二つの心を発動。記事のダミーカードや省略された選択はエンジンで具体化した。1番はタイトルがくろひめ、実際の初手はおろかな埋葬。

|番号|リプレイ|本人の選択数／確認条件|
|---|---|---|
|1|[くろひめ](https://duel-simulator.miyauchidp.dev/replay/6dVFszPx)|150|
|2|[くろひめ+コスト](https://duel-simulator.miyauchidp.dev/replay/Tj4wtz4R)|114|
|3|[ひとひら](https://duel-simulator.miyauchidp.dev/replay/A8QacPjg)|124|
|4|[捕食原生](https://duel-simulator.miyauchidp.dev/replay/2k3GDGTd)|126|
|5|[ロンギネフィラ](https://duel-simulator.miyauchidp.dev/replay/pPTsSBVG)|121|
|6|[簡易融合](https://duel-simulator.miyauchidp.dev/replay/SLmLn6Ap)|132|
|7|[絢爛](https://duel-simulator.miyauchidp.dev/replay/EPqfz8Aw)|80|
|8|[水月](https://duel-simulator.miyauchidp.dev/replay/xy9kssza)|85|
|9|[水月+コスト](https://duel-simulator.miyauchidp.dev/replay/ZxL6sxx3)|91|
|10|[捕食原生+水月](https://duel-simulator.miyauchidp.dev/replay/DeSk5gTK)|97|
|11|[捕食+ビブリスプ](https://duel-simulator.miyauchidp.dev/replay/vGKju2Ra)|115|
|12|[捕食+スノドロ](https://duel-simulator.miyauchidp.dev/replay/RpUbDtmK)|117|
|13|[ひとひら+コスト](https://duel-simulator.miyauchidp.dev/replay/hnmDHSVE)|53|
|14|[簡易融合 ドロバ](https://duel-simulator.miyauchidp.dev/replay/x3BBEqEf)|62|
|15|[66+1 グリフォー対処](https://duel-simulator.miyauchidp.dev/replay/rNHnXhqQ)|170|
|16|[ひとひら 8000](https://duel-simulator.miyauchidp.dev/replay/dEnFY7dL)|ひとひら初動、後攻勝利|
|17|[6688 8200](https://duel-simulator.miyauchidp.dev/replay/AYYRbzNB)|デェアデビル、プリムローズ、ボタン、くろひめ配置済み、後攻勝利|

[共通検査](../../experiments/rikka-openings-20261226/verify.json)の項目2〜4合格。再生15件一致。End判定14件、自動終了1件。書き出し時にも全件の手札に罠・速攻魔法が残らないことを確認する。後手は相手が何も出さずターンを渡す設定で、LP8000から直接攻撃3回で2例とも勝利。17は途中盤面を与えた。後攻席の共通検査は未対応なので [16](../../experiments/rikka-openings-20261226/second-16.json) と [17](../../experiments/rikka-openings-20261226/second-17.json) の局面・行動記録は学習用索引の外に置いた。trace の先頭列は自分0、相手1、winner はエンジン席番号で後攻1。

[再作成](../../experiments/rikka-openings-20261226/rebuild.sh)はリポジトリ直下から bash experiments/rikka-openings-20261226/rebuild.sh で実行。既存出力を上書きする。[台本](../../experiments/rikka-openings-20261226/routes.txt)は番号、初手、操作の順。各操作はコロン区切りで命令、候補、誘発、位置を表す。@ は通常召喚、+ は特殊召喚、! は任意効果の選択または絢爛のリリースあり。略号は [probe.py](../../experiments/rikka-openings-20261226/probe.py) の codes を参照。[取得メモ](../../experiments/rikka-openings-20261226/sources.jsonl)の operations は種類、推定カード番号または元ID、移動元、移動先、移動先位置、裏側指定、プレイヤー、元ID、移動元位置、守備指定の順。画像で未識別のスノードロップと深聖ストレナエは操作と別画像から補完した。取得メモは学習に直接使わない。

独立評価の手札とシードは未設定。学習開始前に評価分離と学習設定単位の検査が必要。ランダム初手への対応率は未測定。学習、モデル採用、アリーナ変更は行っていない。
