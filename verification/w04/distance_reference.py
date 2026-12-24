"""Exact distances from arbitrary-precision integers in units of 2**-1074.

Each output row contains three finite binary64 inputs and the expected
ordered three-component distance, all encoded as hexadecimal bits.
"""

from math import isqrt
from struct import pack, unpack

UNIT = 1 << 52
SIGN = 1 << 63
INF = 2047 * UNIT
MAX = INF - 1


def units(bits):
    """Recover a nonnegative integer multiple of the subnormal quantum."""
    e, tail = divmod(bits & (SIGN - 1), UNIT)
    return ((UNIT + tail) << (e - 1)) if e else tail


def rounded(n):
    """Round sqrt(n) to the binary64 grid using an integer square root."""
    root = isqrt(n)
    shift = max(0, root.bit_length() - 53)
    m = root >> shift
    midpoint_squared = ((2 * m + 1) << shift) ** 2
    if 4 * n > midpoint_squared or (4 * n == midpoint_squared and m % 2):
        m += 1
    return min(INF, (shift << 52) + m)


def reference(point):
    length = 0
    for component in point:
        length = rounded(units(length) ** 2 + units(component) ** 2)
        if length == INF:
            break
    return length


def bits(x):
    return unpack(">Q", pack(">d", x))[0]


def cases():
    yield 0, SIGN, 0
    yield 1, 1, 1
    yield 3, 4, 0
    yield UNIT - 1, 1, 0
    yield UNIT, UNIT - 1, 2
    yield MAX, MAX, 1
    yield MAX, 1, 1
    yield MAX, MAX, MAX
    yield bits(1), bits(1), bits(1)
    for offset in (1, 3):
        scale = (1 << 51) + offset
        for delta in (-1, 0, 1):
            yield bits(3 * scale) + delta, bits(4 * scale), 0
    for delta in (-1, 0, 1):
        yield bits(1), bits(2**-26) + delta, 0
    # Cover every finite exponent field. Vary low significand bits,
    # binade crossings, signs and alignment near the small-component cutoff.
    for e in range(2047):
        x = e * UNIT + (e * 0xABCDEF12345 + 7) % UNIT
        for gap in (0, 1, 9, 26, 27):
            y = max(0, e - gap) * UNIT + (UNIT - 1 - (x % UNIT))
            z = max(0, e - 2) * UNIT + (e * 3 + 1)
            yield x | SIGN, y, z


if __name__ == "__main__":
    for point in cases():
        print(*(f"{v:016x}" for v in (*point, reference(point))))
