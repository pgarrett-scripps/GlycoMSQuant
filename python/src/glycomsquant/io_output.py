"""TSV output writing for quantification results."""

from __future__ import annotations

import math
from pathlib import Path

import polars as pl

from .comparison import SiteComparison, significance_label
from .config import QuantConfig
from .quant import SiteResult


def write_site_tsv(
    results: list[SiteResult],
    config: QuantConfig,
    output_path: Path,
) -> None:
    """Write site-level quantification results to a TSV file."""
    mod_names = [m.name for m in config.modifications]

    fixed_cols = ["protein", "position", "residue", "total_peptides"]
    per_mod_cols = []
    for name in mod_names:
        per_mod_cols.extend([
            f"avg_proportion_{name}",
            f"median_proportion_{name}",
            f"sem_{name}",
            f"stdev_{name}",
            f"num_peptides_{name}",
            f"num_measurements_{name}",
        ])

    rows: list[dict] = []
    for sr in results:
        row: dict = {
            "protein": sr.protein,
            "position": sr.position,
            "residue": sr.residue,
            "total_peptides": sr.total_peptides,
        }
        for name in mod_names:
            ms = sr.mod_stats[name]
            row[f"avg_proportion_{name}"] = ms.avg_proportion
            row[f"median_proportion_{name}"] = ms.median_proportion
            row[f"sem_{name}"] = ms.sem_proportion
            row[f"stdev_{name}"] = ms.stdev_proportion
            row[f"num_peptides_{name}"] = ms.num_peptides
            row[f"num_measurements_{name}"] = ms.num_measurements
        rows.append(row)

    all_cols = fixed_cols + per_mod_cols
    if rows:
        df = pl.DataFrame(rows).select(all_cols)
    else:
        df = pl.DataFrame(schema={col: pl.Utf8 for col in all_cols})

    df.write_csv(output_path, separator="\t")


def write_comparison_tsv(
    comparisons: list[SiteComparison],
    output_path: Path,
) -> None:
    """Write pairwise condition comparison results to a TSV file."""
    if not comparisons:
        return

    cond_a = comparisons[0].condition_a
    cond_b = comparisons[0].condition_b

    columns = [
        "protein", "position", "residue", "modification",
        f"avg_proportion_{cond_a}", f"avg_proportion_{cond_b}",
        f"n_replicates_{cond_a}", f"n_replicates_{cond_b}",
        "u_statistic", "p_value", "adjusted_p_value", "significant",
    ]

    rows: list[dict] = []
    for c in comparisons:
        rows.append({
            "protein": c.protein,
            "position": c.position,
            "residue": c.residue,
            "modification": c.mod_name,
            f"avg_proportion_{cond_a}": c.avg_proportion_a,
            f"avg_proportion_{cond_b}": c.avg_proportion_b,
            f"n_replicates_{cond_a}": c.n_replicates_a,
            f"n_replicates_{cond_b}": c.n_replicates_b,
            "u_statistic": c.u_statistic,
            "p_value": c.p_value,
            "adjusted_p_value": c.adjusted_p_value,
            "significant": significance_label(c.adjusted_p_value),
        })

    df = pl.DataFrame(rows).select(columns)
    df.write_csv(output_path, separator="\t")
