"""observations.npz の読み取りと、評価対局のシードの計算。標準ライブラリだけで動く（ホストの python3 に numpy がないため）。"""
import ast
import struct
import zipfile

ITEM = {'u1': 'B', 'i1': 'b', 'b1': '?', 'u2': 'H', 'i2': 'h', 'u4': 'I', 'i4': 'i', 'u8': 'Q', 'i8': 'q', 'f4': 'f', 'f8': 'd'}


class FormatError(Exception):
    """手本の配列が読めない、または対応していない形式。"""


class Arr:
    """C 順の配列（descr は numpy の dtype.str と同じ表記）。"""
    __slots__ = ('descr', 'shape', 'data')

    def __init__(self, descr, shape, data):
        self.descr, self.shape, self.data = descr, tuple(int(x) for x in shape), bytes(data)
        size = int(descr[2:])
        for x in self.shape:
            size *= x
        if size != len(self.data):
            raise FormatError(f'配列の大きさが合わない: {descr} {self.shape} {len(self.data)} bytes')

    def values(self):
        """1 次元の配列を Python の数の列にする。"""
        if len(self.shape) != 1:
            raise FormatError(f'1 次元の配列ではない: {self.shape}')
        return struct.unpack(f'<{self.shape[0]}{ITEM[self.descr[1:]]}', self.data)


def as_arr(x):
    """Arr はそのまま、numpy の配列は Arr にする（学習入口の load_demos() が返す列用）。"""
    return x if hasattr(x, 'descr') else Arr(x.dtype.str, x.shape, x.tobytes())


def _npy(name, b):
    if b[:6] != b'\x93NUMPY' or b[6] not in (1, 2, 3):
        raise FormatError(f'{name}: npy ではない')
    size, start = (struct.unpack('<H', b[8:10])[0], 10) if b[6] == 1 else (struct.unpack('<I', b[8:12])[0], 12)
    h = ast.literal_eval(b[start:start + size].decode('latin1'))
    descr = h['descr']
    if not isinstance(descr, str) or descr[1:] not in ITEM or descr[0] not in '<|' or (h['fortran_order'] and len(h['shape']) > 1):
        raise FormatError(f'{name}: 未対応の配列 {h}')
    return Arr(descr, h['shape'], b[start + size:])


def load(path):
    """npz の全配列。{名前: Arr}"""
    try:
        with zipfile.ZipFile(path) as z:
            return {n.removesuffix('.npy'): _npy(n, z.read(n)) for n in z.namelist()}
    except FormatError:
        raise
    except Exception as exc:  # 壊れた zip・ヘッダー・圧縮
        raise FormatError(f'読めない: {exc!r}') from exc


# ---- numpy.random.default_rng(seed).integers(1, 2**31 - 1, n)。評価対局の配牌シード（elf_train.battle_games）を同じ値で求める。
# SeedSequence → PCG64 → 32 ビットの Lemire 法。tests/test_verify.py で numpy の値と照合している。
M32, M64, M128 = (1 << 32) - 1, (1 << 64) - 1, (1 << 128) - 1
_PCG = (2549297995355413924 << 64) | 4865540595714422341


def _seed_words(seed):
    if seed < 0:
        raise ValueError(f'シードが負: {seed}')
    ent = [seed & M32]
    while seed := seed >> 32:
        ent.append(seed & M32)
    hc = 0x43b0d7e5

    def hashmix(v):
        nonlocal hc
        v ^= hc
        hc = hc * 0x931e8875 & M32
        v = v * hc & M32
        return v ^ v >> 16

    def mix(x, y):
        r = (0xca01f9dd * x - 0x4973f715 * y) & M32
        return r ^ r >> 16

    pool = [hashmix(ent[i] if i < len(ent) else 0) for i in range(4)]
    for s in range(4):
        for d in range(4):
            if s != d:
                pool[d] = mix(pool[d], hashmix(pool[s]))
    for w in ent[4:]:
        for d in range(4):
            pool[d] = mix(pool[d], hashmix(w))
    hc, out = 0x8b51f9dd, []
    for i in range(8):
        v = pool[i % 4] ^ hc
        hc = hc * 0x58f38ded & M32
        v = v * hc & M32
        out.append(v ^ v >> 16)
    return [out[i] | out[i + 1] << 32 for i in range(0, 8, 2)]


def deal_seeds(seed, n, low=1, high=2**31 - 1):
    """= numpy.random.default_rng(seed).integers(low, high, n).tolist()"""
    w = _seed_words(seed)
    inc = ((w[2] << 64 | w[3]) << 1 | 1) & M128
    state = ((inc + (w[0] << 64 | w[1])) * _PCG + inc) & M128
    buf = []

    def next32():
        nonlocal state
        if not buf:
            state = (state * _PCG + inc) & M128
            x, rot = (state >> 64 ^ state) & M64, state >> 122
            x = (x >> rot | x << (64 - rot)) & M64
            buf.extend((x >> 32, x & M32))  # 下位 32 ビットから使う
        return buf.pop()

    span, out = high - low, []
    while len(out) < n:
        m = next32() * span
        if m & M32 >= (1 << 32) % span:
            out.append(low + (m >> 32))
    return out
