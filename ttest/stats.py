"""One-sample and Welch t-tests, with the p-value computed rather than looked up.

The two-sided p-value is 2 * P(T > |t|), and that tail probability comes from the regularised
incomplete beta function evaluated with a continued fraction, which is the same route numerical
libraries take. df can be fractional, which is exactly what Welch's correction produces.
"""
from __future__ import annotations

import math


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Lentz's method)."""
    max_iterations = 300
    epsilon = 3e-14
    tiny = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iterations + 1):
        m2 = 2 * m
        coefficient = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + coefficient * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + coefficient / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        coefficient = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + coefficient * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + coefficient / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < epsilon:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                 + a * math.log(x) + b * math.log1p(-x))
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def two_sided_p(t: float, df: float) -> float:
    """P(|T| > |t|) for a t distribution with `df` degrees of freedom."""
    if df <= 0:
        raise ValueError("degrees of freedom must be positive")
    if math.isinf(t):
        return 0.0
    x = df / (df + t * t)
    return min(1.0, _betai(df / 2.0, 0.5, x))


def _mean_and_variance(values):
    numbers = [float(value) for value in values]
    if len(numbers) < 2:
        raise ValueError("need at least two observations")
    mean = sum(numbers) / len(numbers)
    variance = sum((value - mean) ** 2 for value in numbers) / (len(numbers) - 1)
    return mean, variance, len(numbers)


def one_sample_t(sample, mu: float = 0.0):
    """Test whether the sample mean differs from `mu`. Returns (t, df, two-sided p)."""
    mean, variance, count = _mean_and_variance(sample)
    if variance == 0:
        raise ValueError("sample has zero variance, so t is undefined")
    standard_error = math.sqrt(variance / count)
    t = (mean - mu) / standard_error
    df = count - 1
    return t, float(df), two_sided_p(t, df)


def welch_t(first, second):
    """Two-sample t-test without assuming equal variances. Returns (t, df, two-sided p)."""
    mean_a, variance_a, count_a = _mean_and_variance(first)
    mean_b, variance_b, count_b = _mean_and_variance(second)
    term_a = variance_a / count_a
    term_b = variance_b / count_b
    denominator = term_a + term_b
    if denominator == 0:
        raise ValueError("both groups have zero variance, so t is undefined")
    t = (mean_a - mean_b) / math.sqrt(denominator)
    df = denominator ** 2 / (term_a ** 2 / (count_a - 1) + term_b ** 2 / (count_b - 1))
    return t, df, two_sided_p(t, df)
