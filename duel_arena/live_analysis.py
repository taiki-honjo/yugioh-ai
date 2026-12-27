"""Stateless, experimental value inference from manually observed external duels.

No duel is created and no opponent hand/deck identity is sampled or required.
Legal actions and recurrent history are unavailable: this is deliberately exposed
as an experimental snapshot value, never as a calibrated win probability/policy.
"""
from collections import Counter
import math
import numpy as np

from .card_db import ATTR_NAMES, RACE_NAMES
from .catalog import DECK_CATALOG, resolve_model

ZONES = ('hand', 'mzone', 'szone', 'grave', 'removed', 'extra')
LOCATIONS = ('deck',) + ZONES
POSITION_IDS = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 8: 6, 10: 7, 12: 8}
PHASES = ('draw', 'standby', 'main1', 'battle_start', 'battle_step', 'damage', 'damage_cal', 'battle', 'main2', 'end')
TYPE_BITS = (1, 2, 4, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608, 16777216, 33554432, 67108864)
LIMITATIONS = '実験的な局面参考値です。合法手・行動履歴・使用済み効果・チェーン・素材・カウンターは再現していません。勝率や推奨手を表すものではありません。'


def integer(value, label, low, high):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f'{label}は{low}〜{high}の整数で指定してください。')
    return value


_IMAGE_STEMS = None


def _available_image_stems():
    global _IMAGE_STEMS
    if _IMAGE_STEMS is None:
        from pathlib import Path
        img_dir = Path(__file__).resolve().parent / 'card_images'
        _IMAGE_STEMS = {p.stem for p in img_dir.iterdir() if p.is_file()} if img_dir.is_dir() else set()
    return _IMAGE_STEMS


def card_choices(db, deck_id=None, query='', codes=None):
    counts = Counter()
    extra_codes = set()
    if deck_id:
        deck = next((d for d in DECK_CATALOG if d['id'] == deck_id), None)
        if not deck:
            raise ValueError('未登録のデッキです。')
        from pathlib import Path
        section = 'main'
        for line in Path(deck['ydk']).read_text().splitlines():
            if line.strip() == '#extra':
                section = 'extra'
            if line.strip() == '!side':
                break
            if line.strip().isdigit():
                counts[int(line.strip())] += 1
                if section == 'extra':
                    extra_codes.add(int(line.strip()))
        cards = [db.get(code) for code in counts]
    elif codes:
        cards = [db.get(int(code)) for code in codes]
    else:
        cards = list(db.cards.values())
    import unicodedata
    def key(name):
        return ''.join(unicodedata.normalize('NFKC', name).casefold().split())
    norm_q = unicodedata.normalize('NFKC', query).strip().casefold()
    compact_q = ''.join(norm_q.split())
    stems = _available_image_stems()
    by_name = {}
    for c in cards:
        if not c:
            continue
        if norm_q:
            cname = unicodedata.normalize('NFKC', c['name']).casefold()
            if norm_q not in cname and compact_q not in ''.join(cname.split()) and norm_q != str(c['code']):
                continue
        name = key(c['name'])
        if name in by_name:
            if deck_id:
                by_name[name]['count'] += counts.get(c['code'], 0)
            continue
        entry = {k: c[k] for k in ('code', 'name', 'atk', 'def', 'frame', 'level', 'type_label', 'attribute', 'race', 'desc')}
        has_img = str(c['code']) in stems or (bool(c.get('alias')) and str(int(c['alias'])) in stems)
        entry.update(count=counts.get(c['code']), extra=c['code'] in extra_codes, has_image=has_img)
        by_name[name] = entry
    results = list(by_name.values())
    if norm_q:
        results.sort(key=lambda c: (
            0 if str(c['code']) == norm_q else 1,
            0 if key(c['name']) == compact_q else 1,
            0 if key(c['name']).startswith(compact_q) else 1,
            len(c['name']),
        ))
    return results[:200 if codes else 100]


def build_observation(data, db, id_codes):
    if not isinstance(data, dict):
        raise ValueError('入力形式が不正です。')
    # Reject secret-card identities, even if supplied by a modified client.
    if set(data) - {'model_id', 'cards', 'own_lp', 'opp_lp', 'turn', 'phase', 'own_first', 'own_turn', 'own_deck_count', 'opp_deck_count', 'opp_hand_count', 'opp_extra_count'}:
        raise ValueError('未対応の入力項目があります。相手の手札の内容は入力しないでください。')
    resolve_model(str(data.get('model_id', '')))
    rows = data.get('cards', [])
    if not isinstance(rows, list) or len(rows) > 150:
        raise ValueError('カード一覧が不正です（最大150枚）。')
    phase = data.get('phase', 'main1')
    if phase not in PHASES:
        raise ValueError('フェイズが不正です。')
    for flag in ('own_first', 'own_turn'):
        if not isinstance(data.get(flag), bool):
            raise ValueError(f'{flag}を指定してください。')
    groups = {(owner, zone): [] for owner in ('self', 'opponent') for zone in LOCATIONS}
    for row in rows:
        if not isinstance(row, dict) or set(row) - {'owner', 'zone', 'code', 'position', 'slot', 'atk', 'def', 'disabled'}:
            raise ValueError('カード入力が不正です。')
        owner, zone = row.get('owner'), row.get('zone')
        if owner not in ('self', 'opponent') or zone not in ZONES:
            raise ValueError('カードの場所が不正です。')
        if owner == 'opponent' and zone in ('hand', 'extra'):
            raise ValueError('相手の手札・非公開EXの内容は入力できません。枚数だけ指定してください。')
        code = integer(row.get('code', 0), 'カードID', 0, 999999999)
        position = integer(row.get('position', 1), '表示形式', 1, 12)
        if position not in (1, 4, 8):
            raise ValueError('表示形式が不正です。')
        if owner == 'opponent' and position == 8 and code:
            raise ValueError('相手の裏側カードは不明カードとして入力してください。')
        if not code and not (owner == 'opponent' and position == 8 and zone in ('mzone', 'szone', 'removed')):
            raise ValueError('公開カード・自分のカードを選択してください。')
        if code and not db.get(code):
            raise ValueError(f'未登録のカードIDです: {code}')
        if zone in ('mzone', 'szone'):
            slot = integer(row.get('slot'), '配置位置', 0, 6 if zone == 'mzone' else 7)
            if any(c['slot'] == slot for c in groups[owner, zone]):
                raise ValueError('同じゾーンに複数のカードがあります。')
        for key in ('atk', 'def'):
            if key in row:
                integer(row[key], '攻撃力・守備力', -2, 65535)
        if 'disabled' in row and not isinstance(row['disabled'], bool):
            raise ValueError('無効状態が不正です。')
        groups[owner, zone].append(dict(row, code=code, position=position))
    for owner, key, zone, maximum in (
        ('self', 'own_deck_count', 'deck', 60), ('opponent', 'opp_deck_count', 'deck', 60),
        ('opponent', 'opp_hand_count', 'hand', 60), ('opponent', 'opp_extra_count', 'extra', 15)):
        groups[owner, zone] = [{'code': 0, 'position': 8} for _ in range(integer(data.get(key, 0), key, 0, maximum))]
    if len(groups['self', 'extra']) > 15:
        raise ValueError('自分のEXデッキは最大15枚です。')
    if sum(map(len, groups.values())) > 160:
        raise ValueError('観測上限の160枚を超えています。残り山札枚数などを確認してください。')
    codes_to_id = {code: cid for cid, code in id_codes.items()}
    attributes = {v: i for i, v in enumerate(('',) + tuple(ATTR_NAMES.values()))}
    races = {v: i for i, v in enumerate(('',) + tuple(RACE_NAMES.values()))}
    cards = np.zeros((1, 160, 41), np.uint8)
    offset = 0
    unknown_ids = set()
    for pi, owner in enumerate(('self', 'opponent')):
        for loc_id, zone in enumerate(LOCATIONS, 1):
            for seq, row in enumerate(sorted(groups[owner, zone], key=lambda r: r.get('slot', 0))):
                code = row['code']
                c = db.get(code) if code else None
                f = cards[0, offset]
                f[2], f[4] = loc_id, pi
                if zone in ('mzone', 'szone', 'grave'):
                    f[3] = row.get('slot', seq) + 1
                f[5] = 7 if zone in ('deck', 'hand', 'extra') else POSITION_IDS[row['position']]
                if c:
                    cid = codes_to_id.get(code, codes_to_id.get(c.get('alias'), 0))
                    if not cid:
                        unknown_ids.add(code)
                    f[0], f[1] = cid >> 8, cid & 255
                    f[7], f[8], f[9] = attributes.get(c['attribute'], 0), races.get(c['race'], 0), min(c['level'], 13)
                    f[11] = bool(row.get('disabled', False))
                    for index, key in ((12, 'atk'), (14, 'def')):
                        value = row.get(key, c[key]) & 65535
                        f[index:index+2] = [value >> 8, value & 255]
                    f[16:41] = [int(bool(c['type'] & bit)) for bit in TYPE_BITS]
                offset += 1
    global_ = np.zeros((1, 23), np.uint8)
    for index, key in ((0, 'own_lp'), (2, 'opp_lp')):
        lp = integer(data.get(key, 8000), key, 0, 65535)
        if not lp:
            raise ValueError('終局した局面は予測評価の対象外です。')
        global_[0, index:index+2] = [lp >> 8, lp & 255]
    global_[0, 4:8] = [min(integer(data.get('turn', 1), 'ターン', 1, 999), 16), PHASES.index(phase), data['own_first'], data['own_turn']]
    global_[0, 8:22] = [len(groups[owner, zone]) for owner in ('self', 'opponent') for zone in LOCATIONS]
    obs = {'cards_': cards, 'global_': global_, 'actions_': np.zeros((1, 128, 12), np.uint8), 'h_actions_': np.zeros((1, 32, 14), np.uint8)}
    return obs, sorted(unknown_ids)


def action_candidates(data, db, obs):
    """Coarse hypotheses only. No activation legality or resolution is claimed."""
    candidates = []
    own_main = data['own_turn'] and data['phase'] in ('main1', 'main2')
    msg = 1 if own_main else 2
    offset = data['own_deck_count']
    for zone in ZONES:
        rows = [(i, c) for i, c in enumerate(data['cards']) if c['owner'] == 'self' and c['zone'] == zone]
        rows.sort(key=lambda item: item[1].get('slot', 0))
        for relative, (index, c) in enumerate(rows):
            meta = db.get(c['code'])
            if not meta:
                continue
            proposals = []
            if own_main and zone == 'hand':
                if meta['type'] & 1:
                    if data['cards'] and sum(x['owner']=='self' and x['zone']=='mzone' and x.get('slot', 9)<5 for x in data['cards']) < 5:
                        proposals.extend([('通常召喚', 4), ('裏守備セット', 5)])
                elif sum(x['owner']=='self' and x['zone']=='szone' and x.get('slot', 9)<5 for x in data['cards']) < 5:
                    proposals.append(('セット', 1))
            if own_main and zone == 'extra':
                proposals.append(('特殊召喚', 3))
            if zone not in ('extra',) and (meta['type'] & 32 or meta['type'] & 6):
                if own_main or meta['type'] & (32 | 4 | 65536) or zone != 'hand':
                    if not c.get('disabled'):
                        proposals.append(('効果発動', 8))
            for label, act in proposals:
                if len(candidates) >= 127:
                    break
                n = len(candidates)
                row = obs['actions_'][0, n]
                row[0] = offset + relative + 1
                row[1:3] = obs['cards_'][0, offset + relative, :2]
                row[3], row[4] = msg, act
                row[6] = 1 if act == 8 else 0
                candidates.append({'card_index': index, 'label': f"{label} {meta['name']}（条件未検証）", 'act': act, 'legality_verified': False})
        offset += len(rows)
    row = obs['actions_'][0, len(candidates)]
    row[3] = msg
    if own_main:
        row[7] = 3
    else:
        row[4] = 9
    candidates.append({'card_index': None, 'label': 'ターン終了' if own_main else '発動しない', 'legality_verified': False})
    return candidates


def analyze(data, db, pool):
    from .engine import clamp_obs, init_rnn_state, _softmax
    obs, unknown = build_observation(data, db, pool.id_codes)
    candidates = action_candidates(data, db, obs)
    info = {key: np.array([0], np.int32) for key in ('to_play', 'public_chain_length', 'public_chain_player', 'public_chain_card_id', 'public_chain_effect')}
    _, logits, value, _ = pool.infer(data['model_id'], init_rnn_state(), clamp_obs(obs), info)
    if not math.isfinite(value) or not np.isfinite(logits[:len(candidates)]).all():
        raise ValueError('モデルが有効な参考値を返しませんでした。')
    probs = _softmax(logits[:len(candidates)])
    for c, prob in zip(candidates, probs):
        c['prob'] = float(prob)
    candidates.sort(key=lambda c: -c['prob'])
    return {'value': value, 'perspective': 'self', 'experimental': True, 'limitations': LIMITATIONS,
            'unknown_card_ids': unknown, 'model_id': data['model_id'], 'opponent_hand': 'unknown',
            'candidates': candidates, 'candidate_type': 'unverified_hypotheses',
            'label': '自分寄り' if value > .1 else '相手寄り' if value < -.1 else '拮抗'}
