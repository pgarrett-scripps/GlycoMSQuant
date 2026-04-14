"""Tests for the comparison module."""

import math

from glycomsquant.comparison import (
    _mann_whitney_u,
    _normal_sf,
    benjamini_hochberg,
    compare_conditions,
    significance_label,
)
from glycomsquant.quant import ModStats, SiteResult


class TestMannWhitneyU:
    def test_identical_samples(self):
        u, p = _mann_whitney_u([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        assert p > 0.5  # not significant

    def test_clearly_different(self):
        u, p = _mann_whitney_u([1.0, 2.0, 3.0], [10.0, 11.0, 12.0])
        assert p < 0.1  # should be significant

    def test_empty_sample(self):
        u, p = _mann_whitney_u([], [1.0, 2.0])
        assert math.isnan(u)
        assert math.isnan(p)

    def test_single_element_each(self):
        u, p = _mann_whitney_u([1.0], [2.0])
        assert not math.isnan(u)

    def test_ties(self):
        # All tied within groups — U should be 0 (perfectly separated)
        u, p = _mann_whitney_u([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])
        assert u == 0.0
        # Normal approximation is imprecise for tiny n with ties, just check it runs
        assert not math.isnan(p)


class TestNormalSf:
    def test_zero(self):
        assert abs(_normal_sf(0.0) - 0.5) < 0.01

    def test_large_positive(self):
        assert _normal_sf(4.0) < 0.001

    def test_negative(self):
        assert _normal_sf(-1.0) > 0.5


class TestBenjaminiHochberg:
    def test_basic(self):
        pvals = [0.01, 0.04, 0.03, 0.20]
        adj = benjamini_hochberg(pvals)
        # All adjusted p-values should be >= their raw values
        for raw, adjusted in zip(pvals, adj):
            assert adjusted >= raw or math.isnan(adjusted)
        # Should be monotonically non-decreasing when sorted by raw
        sorted_pairs = sorted(zip(pvals, adj), key=lambda x: x[0])
        for i in range(1, len(sorted_pairs)):
            assert sorted_pairs[i][1] >= sorted_pairs[i - 1][1] - 1e-10

    def test_empty(self):
        assert benjamini_hochberg([]) == []

    def test_nan_preserved(self):
        adj = benjamini_hochberg([0.01, float("nan"), 0.05])
        assert math.isnan(adj[1])
        assert not math.isnan(adj[0])
        assert not math.isnan(adj[2])

    def test_all_significant(self):
        adj = benjamini_hochberg([0.001, 0.002, 0.003])
        for p in adj:
            assert p < 0.05


class TestSignificanceLabel:
    def test_levels(self):
        assert significance_label(0.0001) == "***"
        assert significance_label(0.005) == "**"
        assert significance_label(0.03) == "*"
        assert significance_label(0.1) == ""
        assert significance_label(float("nan")) == ""


class TestCompareConditions:
    def _make_site_result(self, protein, position, residue, mod_stats):
        return SiteResult(
            protein=protein, position=position, residue=residue,
            total_peptides=1, mod_stats=mod_stats,
        )

    def test_basic_comparison(self):
        stats_a = {
            "Unmod": ModStats(0.3, 0.3, 0.05, 0.1, 1, 3, [0.2, 0.3, 0.4]),
            "Mod": ModStats(0.7, 0.7, 0.05, 0.1, 1, 3, [0.6, 0.7, 0.8]),
        }
        stats_b = {
            "Unmod": ModStats(0.8, 0.8, 0.05, 0.1, 1, 3, [0.7, 0.8, 0.9]),
            "Mod": ModStats(0.2, 0.2, 0.05, 0.1, 1, 3, [0.1, 0.2, 0.3]),
        }
        results_a = [self._make_site_result("P1", 5, "N", stats_a)]
        results_b = [self._make_site_result("P1", 5, "N", stats_b)]

        comparisons = compare_conditions(
            results_a, results_b, "CondA", "CondB", ["Unmod", "Mod"]
        )
        assert len(comparisons) == 2
        assert comparisons[0].condition_a == "CondA"
        assert comparisons[0].condition_b == "CondB"
        # P-values should be real numbers
        for c in comparisons:
            assert not math.isnan(c.p_value)
            assert not math.isnan(c.adjusted_p_value)

    def test_no_shared_sites(self):
        results_a = [self._make_site_result("P1", 5, "N", {})]
        results_b = [self._make_site_result("P2", 5, "N", {})]
        comparisons = compare_conditions(results_a, results_b, "A", "B", ["Unmod"])
        assert len(comparisons) == 0

    def test_empty_proportions(self):
        stats_a = {"Unmod": ModStats(float("nan"), float("nan"), float("nan"), float("nan"), 0, 0, [])}
        stats_b = {"Unmod": ModStats(float("nan"), float("nan"), float("nan"), float("nan"), 0, 0, [])}
        results_a = [self._make_site_result("P1", 5, "N", stats_a)]
        results_b = [self._make_site_result("P1", 5, "N", stats_b)]
        comparisons = compare_conditions(results_a, results_b, "A", "B", ["Unmod"])
        assert len(comparisons) == 1
        assert math.isnan(comparisons[0].p_value)
