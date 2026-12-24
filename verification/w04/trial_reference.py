"""Reproduce the W04 trial fixtures using integer cutoffs and subset enumeration.

This standalone calculation neither imports Rust results nor updates the tests.
"""

from itertools import product
from struct import pack, unpack

MASK = 2**64 - 1
GAMMA = 0x9E3779B97F4A7C15


def splitmix(value):
    """Apply the v1 word permutation with unsigned 64-bit arithmetic."""
    value = (value + GAMMA) & MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
    return value ^ (value >> 31)


def domain(label):
    """Compute the FNV-1a purpose or case number over its UTF-8 bytes."""
    value = 0xCBF29CE484222325
    for byte in label.encode("utf-8"):
        value = ((value ^ byte) * 0x100000001B3) & MASK
    return value


def word(seed, step, purpose, item, component=0, draw=0):
    """Extend the initial word with each logical coordinate in order."""
    value = splitmix(seed ^ 0x6A09E667F3BCC909)
    for coordinate in (step, purpose, item, component, draw):
        value = splitmix(value ^ splitmix(coordinate + GAMMA))
    return value


def stream(label, paired):
    """Resolve replicate zero of a case or pairing group under root 71."""
    return word(71, 0, domain("staged_math.experiment.stream.v1"),
                int(paired), domain(label), 0)


FORMATION = domain("staged_physics.connection.formation.v1")
BREAKAGE = domain("staged_physics.connection.breakage.v1")


def samples(seed):
    """Return binary64 uniform bits for boundary 12 and item 9."""
    for purpose in (FORMATION, BREAKAGE):
        value = (word(seed, 12, purpose, 9) >> 11) / 2**53
        yield unpack(">Q", pack(">d", value))[0]


def trajectory(seed):
    """Enumerate all proposals on the path AB, BC, CD after each breakage."""
    active = [0, 17, 0]
    issued = 17
    for step in range(16):
        # Both thresholds are exact multiples of the 53-bit grid spacing.
        for row, identity in enumerate(active):
            if identity and word(seed, step, BREAKAGE, identity) < 2**62:
                active[row] = 0
        attempts = [word(seed, step, FORMATION, key) < 3 * 2**62 for key in (7, 9, 8)]
        feasible = []
        for subset in product((0, 1), repeat=3):
            if any(take and not ok for take, ok in zip(subset, attempts)):
                continue
            a, b, c = [int(old != 0) + take for old, take in zip(active, subset)]
            if a + b <= 1 and b + c <= 1:
                feasible.append(subset)
        # Prefer count, then inclusion of BC, AB and CD in that order.
        rank = (1, 0, 2)
        winners = max(feasible, key=lambda s: (sum(s), *(s[i] for i in rank)))
        for row in rank:
            if winners[row]:
                issued += 1
                active[row] = issued
        yield step, tuple(active), issued


def paired_breakages():
    """Compare two lifetimes of AB with an unrelated CD in the second case."""
    seed = stream("test", True)
    for step, ab in [(12, 9), (14, 10)]:
        # Include the retired key at 14 to distinguish stale correspondence.
        for key in sorted({7, 9, ab}):
            sample = word(seed, step, BREAKAGE, key)
            yield step, key, hex(sample), sample < 2**63


if __name__ == "__main__":
    # Fixed public staged-math test vector, independent of the path fixture.
    assert word(17, 2, 3, 4, 5, 6) == 0x995BEEF154ED1885
    for label, paired in [("chain", False), ("test", True)]:
        seed = stream(label, paired)
        print(label, seed, *(hex(bits) for bits in samples(seed)))
    for boundary, rows, high in trajectory(stream("chain", False)):
        print(boundary, rows, high)
    for trial in paired_breakages():
        print("paired", *trial)
