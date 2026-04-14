"""TSV output writing for quantification results."""

from __future__ import annotations

import math
from pathlib import Path

import polars as pl

from .config import QuantConfig
from .quant import SiteResult


def write_site_tsv(
    results: list[SiteResult],
    config: QuantConfig,
    output_path: Path,
) -> None:
    """Write site-level quantification results to a TSV file."""
    mod_names = [m.name for m in config.modifications]

    # Build column names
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
            row[f"avg_proportion_{name}"] = _fmt_float(ms.avg_proportion)
            row[f"median_proportion_{name}"] = _fmt_float(ms.median_proportion)
            row[f"sem_{name}"] = _fmt_float(ms.sem_proportion)
            row[f"stdev_{name}"] = _fmt_float(ms.stdev_proportion)
            row[f"num_peptides_{name}"] = ms.num_peptides
            row[f"num_measurements_{name}"] = ms.num_measurements
        rows.append(row)

    all_cols = fixed_cols + per_mod_cols
    if rows:
        df = pl.DataFrame(rows).select(all_cols)
    else:
        df = pl.DataFrame(schema={col: pl.Utf8 for col in all_cols})

    df.write_csv(output_path, separator="\t")


def write_peptide_detail_tsv(
    detail_records: list[dict],
    output_path: Path,
) -> None:
    """Write peptide-level detail TSV."""
    columns = ["protein", "position", "peptide", "bare_sequence", "mod_state", "sample", "intensity"]
    if detail_records:
        df = pl.DataFrame(detail_records).select(columns)
    else:
        df = pl.DataFrame(schema={col: pl.Utf8 for col in columns})
    df.write_csv(output_path, separator="\t")


def _fmt_float(v: float) -> float:
    """Return the value, replacing NaN with None-like for clean output."""
    if math.isnan(v):
        return float("nan")
    return v
