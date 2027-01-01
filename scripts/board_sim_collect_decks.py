"""board_sim_collect_failures.py が使うデッキ別の設定。デッキを足すときは、このファイルに DeckConfig を 1 つ足して CONFIGS に入れる。

デッキ固有の知識（目標盤面・初動の札・実戦での盤面判定・評価手札と学習済み手札の場所）はすべてここに置き、収集の本体には書かない。
標準ライブラリだけで動く。"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import NamedTuple, Optional


class Source(NamedTuple):
    """手札の一覧の場所。path はリポジトリからの相対パス（無ければ共有資産ルート）か絶対パス。

    split: 手本フォルダの区分（<split>-index.json と <split>/<case_id>/record.json）。
    key:   JSON の中の配列の場所（a.b.c の形。空なら最上位）。.jsonl なら 1 行 1 件。split とはどちらか一方だけ。
    column: 1 件が配列で、5 枚の配列が複数入っているときに、手札の列を決める（最終盤面がちょうど 5 枚の件を手札と取り違えないため）。"""
    path: str
    key: str = ''
    split: Optional[str] = None
    column: Optional[int] = None


class Goal(NamedTuple):
    """サイトに渡す目標盤面の 1 段階。「少なくともこのカードがそろう」という条件で、伏せ・表示形式・空きゾーンは指定できない。"""
    id: str
    name: str
    field: tuple[int, ...]
    hand: tuple[int, ...] = ()
    grave: tuple[int, ...] = ()
    removed: tuple[int, ...] = ()
    zones: Optional[tuple[int, ...]] = None  # field と 1 対 1 のゾーン番号（docs/board-sim-share-format.md）

    def share(self) -> dict:
        return {'field': list(self.field), 'hand': list(self.hand), 'grave': list(self.grave), 'removed': list(self.removed)}


class Judgement(NamedTuple):
    """実戦での盤面判定。checks がすべて真で violations が空なら、実戦でも使える盤面。"""
    checks: dict[str, bool]
    violations: list[str]  # デッキ固有の方針違反（全デッキ共通の違反は本体が調べる）


@dataclass(frozen=True)
class DeckConfig:
    name: str                       # --config に書く名前
    deck: str                       # エンジンのデッキ名（ENGINE_DECKS の <deck>.ydk）。scripts/verify/policy/<deck>.json の名前でもある
    family: str                     # 手札キーの頭。policy の hand_family と同じ
    ydk: str                        # 既定のデッキ
    goals: tuple[Goal, ...]         # やさしい順。最初が「核」、最後が「フル」
    judge: Callable[[dict, list[dict]], Judgement]   # (1 ターン目終了時の自分の盤面, 1 ターン目の行動) → 実戦判定
    has_starter: Callable[[frozenset[int]], bool]    # 初手（同名をそろえた番号）に初動の札があるか。同じ手札には必ず同じ答えを返す
    main_recipe: Optional[Mapping[int, int]] = None  # 構築の取り違えを防ぐための枚数表（None なら調べない）
    extra_recipe: Optional[Mapping[int, int]] = None
    substitutes: Mapping[str, Source] = field(default_factory=dict)  # policy のうちホストで読めない評価（entry_attr:<名前>・eval_seed:<番号>）の控え
    learned: tuple[Source, ...] = ()                 # model が学習した手札
    model: str = ''                                  # 既定のモデル（manifest.json のあるフォルダ）
    model_sha256: Optional[tuple[str, str]] = None   # 既定モデルの (base.flax_model, chain-head.flax_model) の sha256


# --- 三幻魔 ---

HAMON, RAVIEL, URIA, MARTYR, CONTROLLER = 50251045, 96345184, 23856331, 59138498, 22734799
LIBERATION, THUNDERCLAP, PARADISE, GOUSATSU, SOUL, BOLT = 38776201, 1259915, 65861210, 50147815, 7044562, 89753095
SUPER_THUNDER, FOUR, FIREWALL, HYDRIVE, ZEALANTIS = 15291624, 27519978, 5043010, 13203964, 45112597
LEVEL10 = frozenset({HAMON, RAVIEL, URIA})
SACRED_BEASTS_HAND_TRAPS = frozenset({97268402, 94145021, 23434538, 59438930, 14558127, 42141493})
FACEDOWN = 0xA
MAIN_ZONES, EXTRA_ZONES = frozenset(range(5)), (5, 6)
FOUR_ZONE = 2  # メイン3（四花②で出す 2 体の置き場所は、メイン1・2）


def sacred_beasts_starter(hand: frozenset[int]) -> bool:
    """1 枚初動と、殉教者との 2 枚初動（2027-01-01 の両構築の全初手調査と同じ基準）。妥協初動（失楽園＋3 枚など）は数えない。"""
    return bool(hand & {HAMON, RAVIEL, SOUL, BOLT, LIBERATION}) or MARTYR in hand and bool(hand & {THUNDERCLAP, PARADISE, URIA})


def four_spent(acts: list[dict]) -> bool:
    """1 ターン目に四花繚乱②を使い、その後に出し直していないか（出し直すと、相手ターンにまた使える）。"""
    used = False
    for a in acts:
        if a['act'] == 'Activate' and a['code'] == FOUR:
            used = True
        elif a['act'] == 'SpSummon' and a['code'] == FOUR or a['act'] == 'Activate' and a['code'] == ZEALANTIS:
            used = False
    return used


def judge_sacred_beasts(board: dict, acts: list[dict]) -> Judgement:
    """相手ターンに動ける形かを、1 ターン目終了時の盤面だけから見る（相手ターンを実際に動かして確かめるわけではない）。

    置き場所の条件は、全初手調査（census_hydra.py・census_zeroday.py の evaluate_board）と同じ。"""
    monsters = {c['zone']: c['code'] for c in board['field'] if c['zone'] < 7}
    spells = [c for c in board['field'] if c['zone'] >= 7]
    codes, hand, grave = list(monsters.values()), board['hand'], board['grave']
    gousatsu = any(c['code'] == GOUSATSU and c['position'] & FACEDOWN for c in spells)
    # 合殺①で手札・墓地の「三幻魔」モンスターを出し、合殺②で手札・場のレベル10の三幻魔 3 体を融合する。X素材のレベル10は使えない
    ready = sum(c in LEVEL10 for c in [*codes, *hand])
    revive = {*hand, *grave} & (LEVEL10 | {MARTYR, CONTROLLER})
    free = bool(MAIN_ZONES - monsters.keys())
    fusion = gousatsu and free and (ready >= 2 and bool(LEVEL10 & set(grave)) or ready >= 3 and bool(revive))
    checks = {
        '超雷龍（EXゾーン）': SUPER_THUNDER in [monsters.get(z) for z in EXTRA_ZONES],
        '合殺の伏せ': gousatsu,
        '場のウリア': URIA in codes,
        '相手ターン融合の準備': fusion,
        '四花繚乱（メイン3）': monsters.get(FOUR_ZONE) == FOUR,
        'メイン1・2の空き': not {0, 1} & monsters.keys(),
        '四花の蘇生先': {FIREWALL, HYDRIVE} <= set(grave),
        '四花②が未使用': not four_spent(acts),
    }
    left = sorted(set(codes) & SACRED_BEASTS_HAND_TRAPS)  # 表側でも、場に残したら手札で使えない（初動メモの試験 sb_doc_test.py と同じ）
    return Judgement(checks, [f'手札誘発のモンスターを場に残した: {left}'] if left else [])


SACRED_BEASTS_GOALS = (
    Goal('core', '核（超雷龍＋合殺＋ウリア）', (SUPER_THUNDER, GOUSATSU, URIA)),
    Goal('core-four', '核＋四花繚乱', (SUPER_THUNDER, GOUSATSU, URIA, FOUR)),
    Goal('full', 'フル（核＋四花繚乱＋墓地にファイアウォール・ハイドライブ）', (SUPER_THUNDER, GOUSATSU, URIA, FOUR), grave=(FIREWALL, HYDRIVE)),
)
SACRED_BEASTS_MAIN = {
    97268402: 3, 94145021: 2, MARTYR: 3, 23434538: 1, 59438930: 2, 14558127: 3, CONTROLLER: 1, URIA: 1, HAMON: 3, RAVIEL: 3, SOUL: 2,
    BOLT: 2, LIBERATION: 3, PARADISE: 2, THUNDERCLAP: 3, GOUSATSU: 1, 42141493: 3, 25311006: 2}
SACRED_BEASTS_EXTRA = {c: 1 for c in (SUPER_THUNDER, 7894706, 70636044, 41999284, 84121193, 48736598, 29301450, FIREWALL, ZEALANTIS, FOUR,
                                      98127546, HYDRIVE, 7594154)}
SACRED_BEASTS_EVAL = 'experiments/auto-demo-sb-20261216/sacredbeasts/v6/eval-cases.json'
SACRED_BEASTS_RUNS = 'experiments/sacred-beasts-ai-20261212'


def sacred_beasts(name: str, ydk: str, main: dict[int, int], extra: dict[int, int]) -> DeckConfig:
    return DeckConfig(
        name=name, deck='SacredBeasts', family='sacredbeasts', ydk=ydk, goals=SACRED_BEASTS_GOALS, judge=judge_sacred_beasts,
        has_starter=sacred_beasts_starter, main_recipe={**SACRED_BEASTS_MAIN, **main}, extra_recipe={**SACRED_BEASTS_EXTRA, **extra},
        # 学習入口（sb_rl.py）の一覧の控え。opening の 1 件は [名前, 系統, 最終盤面, 手札] なので、手札の列を指定する
        substitutes={'entry_attr:CASES': Source(SACRED_BEASTS_EVAL, 'opening', column=3),
                     'entry_attr:DT.CASES': Source(SACRED_BEASTS_EVAL, 'doc', column=2)},
        learned=(Source(f'{SACRED_BEASTS_RUNS}/set-20261212/demos', split='train'), Source(f'{SACRED_BEASTS_RUNS}/set-20261213/demos', split='train')),
        model=f'{SACRED_BEASTS_RUNS}/run-20261213/checkpoints/004065099-s0110',
        model_sha256=('5a17c170c03ffa39d8fbb27d8ff6c35fd3e37fbd6f224dcbd7004487b702a0a4', '4ab6720628e8e1f2f8ee44ed13699d6284da835c0b1beebc5fff718cfb5d7431'))


CONFIGS: dict[str, DeckConfig] = {c.name: c for c in (
    sacred_beasts('sb-hydra-20270101', 'experiments/sb-hydra-20270101/decks/SacredBeasts.ydk', {}, {30342076: 1, 13536606: 1}),
    sacred_beasts('sb-zeroday-20270101', 'experiments/sb-zeroday-20270101/decks/SacredBeasts.ydk',
                  {97268402: 2, 8662794: 1}, {37458564: 1, 94259633: 1}),
)}
