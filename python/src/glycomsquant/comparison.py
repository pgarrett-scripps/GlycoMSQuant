"""Statistical comparison between experimental conditions."""

from __future__ import annotations

import dataclasses
import math

from .quant import SiteResult


@dataclasses.dataclass
class SiteComparison:
    """Result of comparing one modification at one site between two conditions."""

    protein: str
    position: int
    residue: str
    mod_name: str
    condition_a: str
    condition_b: str
    avg_proportion_a: float
    avg_proportion_b: float
    n_replicates_a: int
    n_replicates_b: int
    u_statistic: float
    p_value: float
    adjusted_p_value: float  # set after BH correction


def _mann_whitney_u(x: list[float], y: list[float]) -> tuple[float, float]:
    """Compute the Mann-Whitney U test statistic and two-sided p-value.

    Uses the normal approximation with tie correction.
    Returns (U, p_value). If either sample is empty, returns (nan, nan).
    """
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return (float("nan"), float("nan"))

    # Rank all values together
    combined = [(v, "x") for v in x] + [(v, "y") for v in y]
    combined.sort(key=lambda t: t[0])

    # Assign ranks with tie handling (average ranks)
    n = nx + ny
    ranks: list[float] = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n - 1 and combined[j + 1][0] == combined[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1  # 1-based
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        i = j + 1

    # Sum ranks for x group
    rank_sum_x = sum(ranks[k] for k in range(n) if combined[k][1] == "x")

    u_x = rank_sum_x - nx * (nx + 1) / 2
    u_y = nx * ny - u_x
    u = min(u_x, u_y)

    # Normal approximation for p-value
    mu = nx * ny / 2.0
    tie_counts: dict[float, int] = {}
    for val, _ in combined:
        tie_counts[val] = tie_counts.get(val, 0) + 1
    tie_correction = sum(t ** 3 - t for t in tie_counts.values()) / (n * (n - 1))
    sigma_sq = nx * ny * ((n + 1) / 12.0 - tie_correction)

    if sigma_sq <= 0:
        return (u, 1.0)

    z = abs(u - mu) / math.sqrt(sigma_sq)
    p_value = 2.0 * _normal_sf(z)

    return (u, p_value)


def _normal_sf(z: float) -> float:
    """Survival function (1 - CDF) for the standard normal distribution.

    Uses the Abramowitz & Stegun rational approximation (error < 7.5e-8).
    """
    if z < 0:
        return 1.0 - _normal_sf(-z)

    b0 = 0.2316419
    b1, b2, b3, b4, b5 = (
        0.319381530, -0.356563782,
        1.781477937, -1.821255978, 1.330274429,
    )
    t = 1.0 / (1.0 + b0 * z)
    t_pow = t
    poly = b1 * t_pow
    t_pow *= t
    poly += b2 * t_pow
    t_pow *= t
    poly += b3 * t_pow
    t_pow *= t
    poly += b4 * t_pow
    t_pow *= t
    poly += b5 * t_pow

    pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return pdf * poly


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Apply Benjamini-Hochberg FDR correction to a list of p-values.

    Returns adjusted p-values in the same order as the input.
    NaN p-values are preserved as NaN.
    """
    n = len(p_values)
    if n == 0:
        return []

    valid = [(p, i) for i, p in enumerate(p_values) if not math.isnan(p)]
    nan_indices = {i for p, i in ((p, i) for i, p in enumerate(p_values)) if math.isnan(p)}

    valid.sort(key=lambda t: t[0])
    m = len(valid)

    adjusted = [float("nan")] * n

    if m == 0:
        return adjusted

    prev = float("inf")
    for rank_minus_1 in range(m - 1, -1, -1):
        p, orig_idx = valid[rank_minus_1]
        rank = rank_minus_1 + 1
        adj_p = min(p * m / rank, prev, 1.0)
        adjusted[orig_idx] = adj_p
        prev = adj_p

    return adjusted


def significance_label(adjusted_p: float) -> str:
    """Return significance marker based on adjusted p-value."""
    if math.isnan(adjusted_p):
        return ""
    if adjusted_p < 0.001:
        return "***"
    if adjusted_p < 0.01:
        return "**"
    if adjusted_p < 0.05:
        return "*"
    return ""


def compare_conditions(
    site_results_a: list[SiteResult],
    site_results_b: list[SiteResult],
    condition_name_a: str,
    condition_name_b: str,
    mod_names: list[str],
) -> list[SiteComparison]:
    """Compare two conditions at each site using Mann-Whitney U test.

    site_results must be computed with sum_intensities_across_samples=False
    so that raw_proportions in ModStats contains per-replicate values.

    Returns comparisons with BH-corrected p-values.
    """
    b_index: dict[tuple[str, int], SiteResult] = {
        (sr.protein, sr.position): sr for sr in site_results_b
    }

    comparisons: list[SiteComparison] = []

    for sr_a in site_results_a:
        sr_b = b_index.get((sr_a.protein, sr_a.position))
        if sr_b is None:
            continue

        for mod_name in mod_names:
            stats_a = sr_a.mod_stats.get(mod_name)
            stats_b = sr_b.mod_stats.get(mod_name)
            if stats_a is None or stats_b is None:
                continue

            props_a = stats_a.raw_proportions
            props_b = stats_b.raw_proportions

            if not props_a and not props_b:
                u_stat, p_val = float("nan"), float("nan")
            else:
                u_stat, p_val = _mann_whitney_u(props_a, props_b)

            comparisons.append(SiteComparison(
                protein=sr_a.protein,
                position=sr_a.position,
                residue=sr_a.residue,
                mod_name=mod_name,
                condition_a=condition_name_a,
                condition_b=condition_name_b,
                avg_proportion_a=stats_a.avg_proportion,
                avg_proportion_b=stats_b.avg_proportion,
                n_replicates_a=stats_a.num_measurements,
                n_replicates_b=stats_b.num_measurements,
                u_statistic=u_stat,
                p_value=p_val,
                adjusted_p_value=float("nan"),
            ))

    # Apply BH correction
    raw_pvals = [c.p_value for c in comparisons]
    adj_pvals = benjamini_hochberg(raw_pvals)
    for comp, adj_p in zip(comparisons, adj_pvals):
        comp.adjusted_p_value = adj_p

    return comparisons
