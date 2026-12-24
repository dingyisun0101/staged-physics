"""W03 analytic predictions in normal coordinates. No simulation-library imports."""
import numpy as np

N = 256
THERMAL = ("bath", "baoab", "quarter", "half", "bath-word", "baoab-word")
FINITE = ("word", "real", "rk4-word")
CHAIN = {"baoab", "quarter", "half", "baoab-word", "rk4-word"}
DRIVEN = {"bath-word", "baoab-word"}
JUMP = 1 / 32
FREQUENCY = {"quarter": 4, "half": 2}
LAMBDA = 3 - 2 * np.cos(np.pi * np.arange(N) / N)
BASIS = np.sqrt(2 / N) * np.cos(np.pi / N * np.outer(np.arange(N), np.arange(N) + 0.5))
BASIS[0] = 1 / np.sqrt(N)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def bands(case):
    if case in CHAIN:
        return {"low": slice(0, N//2), "high": slice(N//2, N)}
    return {"sites": slice(0, N)}


def transpose(a):
    return a.swapaxes(-1, -2)


def covariance_sum(matrix, noise, n):
    """Sum M^j Q (M^j)^T by doubling, with a power-of-two horizon."""
    require(n > 0 and n & (n-1) == 0, "invalid horizon")
    cov = noise.copy()
    power = matrix
    while n > 1:
        cov = cov + power @ cov @ transpose(power)
        power = power @ power
        n //= 2
    return cov


def stationary(case):
    """Return the full 2x2 covariance and one-time-unit lag product per mode."""
    rate = FREQUENCY.get(case, 64)
    decay = np.exp(-0.5 / rate)
    matrix = np.zeros((N, 2, 2))
    g = np.zeros((N, 2))
    if case in CHAIN:
        d = np.sqrt(LAMBDA) / (2 * rate)
        r = 1 - d**2
        matrix[:, 0, 0] = 1 - (1 + decay) * d**2
        matrix[:, 0, 1] = (1 + decay) * d
        matrix[:, 1, 0] = -(1 + decay) * d * r
        matrix[:, 1, 1] = decay - (1 + decay) * d**2
        g[:, 0], g[:, 1] = d, r
    else:
        matrix[:, 1, 1] = decay
        g[:, 1] = 1
    noise = (1 - decay**2) * g[:, :, None] * g[:, None, :]
    if case in DRIVEN:
        noise[:, 1, 1] += JUMP**2 / 2
    cov = covariance_sum(matrix, noise, 65536)
    require(np.max(abs(cov - matrix @ cov @ transpose(matrix) - noise)) < 1e-11,
            "stationary residual")
    if case not in DRIVEN:
        expected = np.zeros_like(cov)
        expected[:, 1, 1] = 1
        if case in CHAIN:
            expected[:, 0, 0] = 1
            expected[:, 1, 1] -= LAMBDA / (4 * rate**2)
        require(np.max(abs(cov - expected)) < 1e-11, "analytic covariance")
    burn = np.linalg.matrix_power(matrix, 64 * rate)
    gap = np.linalg.matrix_power(matrix, 16 * rate)
    require(np.max(abs(burn @ cov @ transpose(burn))) < 1e-11, "burn-in residual")
    require(np.max(np.sum(abs(gap), axis=2)) < 0.05, "spacing bound")
    return cov, np.linalg.matrix_power(matrix, rate) @ cov


def finite(case, step):
    """Reference in the finite-time units, including the signed impulse after RK4."""
    noise = np.zeros((N, 2, 2))
    if case != "rk4-word":
        noise[:, 1, 1] = 1
        return noise
    u = np.sqrt(LAMBDA) / 64
    p = 1 - u**2 / 2 + u**4 / 24
    b = u - u**3 / 6
    matrix = np.empty_like(noise)
    matrix[:, 0, 0] = matrix[:, 1, 1] = p
    matrix[:, 0, 1], matrix[:, 1, 0] = b, -b
    noise[:, 1, 1] = 2 / step
    return covariance_sum(matrix, noise, step)


def targets(case, step=None):
    """Band averages of second moments and lag products. Square before averaging fourth moments."""
    if case in THERMAL:
        cov, lag = stationary(case)
    else:
        cov = finite(case, step)
    result = {}
    for name, band in bands(case).items():
        def mean(x):
            return float(np.mean(x[band]))
        metrics = {}
        for i, label in enumerate(("x", "y")):
            if i == 0 and case not in CHAIN:
                continue
            var = cov[:, i, i]
            metrics[label] = 0.
            metrics[label+"2"] = mean(var)
            if case in THERMAL:
                metrics[label+"lag"] = mean(lag[:, i, i])
                metrics[label+"drift"] = 0.
                if case not in DRIVEN:
                    metrics[label+"4"] = mean(3 * var**2)
        if case in CHAIN:
            metrics["xy"] = mean(cov[:, 0, 1])
        result[name] = metrics
    return result


def validate():
    """Check the chosen basis against an explicitly assembled open-chain stiffness."""
    incidence = np.diff(np.eye(N), axis=0)
    stiffness = np.eye(N) + incidence.T @ incidence
    require(np.max(abs(BASIS @ BASIS.T - np.eye(N))) < 1e-12, "orthonormality")
    require(np.max(abs(BASIS @ stiffness - LAMBDA[:, None] * BASIS)) < 1e-12, "open ends")
    for case in THERMAL:
        stationary(case)
    bath, lag = stationary("bath-word")
    expected = 1 + JUMP**2 / (2 * (1 - np.exp(-1 / 64)))
    require(abs(bath[0, 1, 1] - expected) < 1e-12, "forced scalar variance")
    require(abs(lag[0, 1, 1] - np.exp(-0.5) * expected) < 1e-12, "scalar lag")
    for n in (256, 512):
        # In an RK4 mode the squared norm decays by p^2 + b^2 per free step.
        u = np.sqrt(LAMBDA) / 64
        norm = 1 - u**6 / 72 + u**8 / 576
        trace = 2 * np.mean(norm[:, None] ** np.arange(n), axis=1)
        observed = np.trace(finite("rk4-word", n), axis1=1, axis2=2)
        require(np.max(abs(observed - trace)) < 1e-11, "RK4 trace")


if __name__ == "__main__":
    validate()
    print("Open-chain spectrum, stationary covariance, lag, burn-in, spacing and RK4 trace verified")
