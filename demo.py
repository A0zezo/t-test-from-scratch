"""Compare two sets of response times, and one set against a target."""
import random

from ttest import one_sample_t, welch_t

rng = random.Random(4)
baseline = [round(rng.gauss(130, 6), 1) for _ in range(30)]
candidate = [round(rng.gauss(124, 6), 1) for _ in range(30)]

def describe(values):
    mean = sum(values) / len(values)
    spread = (sum((value - mean) ** 2 for value in values) / (len(values) - 1)) ** 0.5
    return mean, spread

mean_b, sd_b = describe(baseline)
mean_c, sd_c = describe(candidate)
print(f"baseline:  mean {mean_b:6.2f} ms, sd {sd_b:5.2f}, n {len(baseline)}")
print(f"candidate: mean {mean_c:6.2f} ms, sd {sd_c:5.2f}, n {len(candidate)}")
print()

t, df, p = welch_t(baseline, candidate)
print("welch two-sample test, baseline against candidate")
print(f"  t = {t:.3f}, df = {df:.2f}, two-sided p = {p:.2e}")
print(f"  significant at 5%: {p < 0.05}")
print()

t, df, p = one_sample_t(baseline, mu=130.0)
print("one-sample test, baseline against a 130 ms target")
print(f"  t = {t:.3f}, df = {df:.0f}, two-sided p = {p:.3f}")
print(f"  significant at 5%: {p < 0.05}")
print()

noise_only = [round(rng.gauss(130, 6), 1) for _ in range(30)]
t, df, p = welch_t(baseline, noise_only)
print("two samples from the same distribution")
print(f"  t = {t:.3f}, df = {df:.2f}, two-sided p = {p:.3f}")
print(f"  significant at 5%: {p < 0.05}")

print()
print("critical values from a standard table, checked against the computed p:")
from ttest.stats import two_sided_p
for t_value, degrees in ((2.228, 10), (1.812, 10), (2.086, 20)):
    print(f"  t={t_value}, df={degrees}: p={two_sided_p(t_value, degrees):.4f}")
