"""Three symmetric particles reduced to a single exact relative coordinate."""

from fractions import Fraction


def trajectory():
    """Advance the outer coordinate, including the force across the middle."""
    q, u, active = Fraction(2), Fraction(-3), False
    half = Fraction(1, 2)
    h = half

    def acceleration(x):
        return -3 * x * (active + (abs(x) <= 1) + 2 * (abs(x) <= half))

    for _ in range(3):
        a1 = acceleration(q)
        u2 = u + h * a1 / 2
        a2 = acceleration(q + h * u / 2)
        u3 = u + h * a2 / 2
        a3 = acceleration(q + h * u2 / 2)
        u4 = u + h * a3
        a4 = acceleration(q + h * u3)
        q += h * (u + 2 * u2 + 2 * u3 + u4) / 6
        u += h * (a1 + 2 * a2 + 2 * a3 + a4) / 6
        linked = abs(q) <= (3 * half if active else 1)
        u -= half * (linked - active)
        active = linked
        yield q, u, active


if __name__ == "__main__":
    for step, (position, speed, linked) in enumerate(trajectory(), 1):
        print(step, position, speed, linked)
