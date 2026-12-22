# t-test-from-scratch

One-sample and Welch two-sample t-tests with the p-value computed from the t distribution rather than looked up: the tail probability comes from the regularised incomplete beta function, so fractional degrees of freedom work, which is what Welch produces.

## Layout

```
ttest/stats.py       one_sample_t, welch_t, two_sided_p
tests/test_stats.py   7 tests
demo.py               the run below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
baseline:  mean 129.79 ms, sd  5.43, n 30
candidate: mean 123.98 ms, sd  4.89, n 30

welch two-sample test, baseline against candidate
  t = 4.358, df = 57.37, two-sided p = 5.50e-05
  significant at 5%: True

one-sample test, baseline against a 130 ms target
  t = -0.212, df = 29, two-sided p = 0.834
  significant at 5%: False

two samples from the same distribution
  t = -0.393, df = 55.33, two-sided p = 0.696
  significant at 5%: False

critical values from a standard table, checked against the computed p:
  t=2.228, df=10: p=0.0500
  t=1.812, df=10: p=0.1001
  t=2.086, df=20: p=0.0500
```

`python -m pytest -q`:

```
.......                                                                  [100%]
7 passed in 0.01s
```

## What the numbers say

- Two simulated latency groups (n=30 each, means 129.79 and 123.98): Welch t = 4.358, df = 57.37, two-sided p = 5.50e-05.
- The same baseline against a 130 ms target: t = -0.212, p = 0.834, so no evidence of a difference, which is the right answer when the sample mean is 129.79.
- Two samples drawn from the same distribution: t = -0.393, p = 0.696.
- The computed p-values match a printed table at the critical values: t=2.228 with df 10 gives 0.0500, t=1.812 with df 10 gives 0.1001, t=2.086 with df 20 gives 0.0500.

## Limits

- Two-sided tests only. A one-sided hypothesis needs a different tail and is not offered.
- The assumptions are the textbook ones: independent observations, and for the one-sample test an approximately normal sample. Nothing here checks them.
- No paired test, no non-parametric alternative, no confidence intervals and no correction for multiple comparisons.
- Welch's degrees of freedom use the standard approximation, so p-values in the far tail are approximate.
- Zero variance raises instead of returning an infinite t, because the answer would be meaningless either way.
