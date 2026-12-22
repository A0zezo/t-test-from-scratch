import pytest

from ttest import one_sample_t, welch_t
from ttest.stats import two_sided_p


def test_p_values_match_the_critical_value_table():
    # these t values are the 5% and 10% two-sided critical values from a standard table
    assert two_sided_p(2.228, 10) == pytest.approx(0.05, abs=1e-3)
    assert two_sided_p(1.812, 10) == pytest.approx(0.10, abs=1e-3)
    assert two_sided_p(2.086, 20) == pytest.approx(0.05, abs=1e-3)
    assert two_sided_p(2.042, 30) == pytest.approx(0.05, abs=1e-3)
    assert two_sided_p(0.0, 5) == pytest.approx(1.0)


def test_hand_computed_one_sample():
    sample = [1, 2, 3, 4, 5]
    t, df, p = one_sample_t(sample, mu=3.0)
    assert t == pytest.approx(0.0, abs=1e-12)
    assert df == 4
    assert p == pytest.approx(1.0)
    t, df, p = one_sample_t(sample, mu=0.0)
    assert t == pytest.approx(4.2426, abs=1e-4)      # 3 / (1.5811 / sqrt(5))
    assert p == pytest.approx(0.0132, abs=1e-3)


def test_sign_flips_with_mu_but_p_does_not():
    sample = [10.1, 9.8, 10.3, 9.9, 10.0, 10.2]
    below, _, p_below = one_sample_t(sample, mu=9.55)
    above, _, p_above = one_sample_t(sample, mu=10.55)
    assert below > 0 > above
    assert p_below == pytest.approx(p_above)


def test_welch_identical_groups():
    group = [5.0, 6.0, 7.0, 8.0]
    t, df, p = welch_t(group, group)
    assert t == pytest.approx(0.0)
    assert p == pytest.approx(1.0)
    assert df == pytest.approx(6.0)


def test_welch_separated_groups_are_significant():
    first = [10.0, 10.5, 9.5, 10.2, 9.8]
    second = [14.0, 14.5, 13.5, 14.2, 13.8]
    t, df, p = welch_t(first, second)
    assert t < -5
    assert p < 0.001
    assert df == pytest.approx(8.0, abs=0.01)


def test_welch_df_is_fractional_with_unequal_variances():
    first = [1.0, 1.1, 0.9, 1.05]
    second = [5.0, 9.0, 1.0, 7.0, 3.0]
    _, df, _ = welch_t(first, second)
    assert df != int(df)


def test_validation():
    with pytest.raises(ValueError):
        one_sample_t([1.0])
    with pytest.raises(ValueError):
        one_sample_t([2.0, 2.0, 2.0])
    with pytest.raises(ValueError):
        welch_t([1.0], [1.0, 2.0])
