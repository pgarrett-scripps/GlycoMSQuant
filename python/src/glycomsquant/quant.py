"""Core PTM site quantification algorithm."""

from __future__ import annotations

import dataclasses
import math
import re
from collections import defaultdict

import polars as pl

from .config import QuantConfig
from .peptide import (
    ModInPeptide,
    build_static_mod_lookup,
    get_mod_state_at_position,
    parse_sage_peptide,
    strip_static_mods,
)


@dataclasses.dataclass
class ModStats:
    """Statistics for one modification state at a site."""

    avg_proportion: float
    median_proportion: float
    sem_proportion: float
    stdev_proportion: float
    num_peptides: int
    num_measurements: int


@dataclasses.dataclass
class SiteResult:
    """Quantification result for a single candidate site."""

    protein: str
    position: int  # 1-based
    residue: str
    total_peptides: int
    mod_stats: dict[str, ModStats]  # mod_name -> stats


# ---------------------------------------------------------------------------
# Candidate site identification
# ---------------------------------------------------------------------------


def determine_candidate_residues(
    sage_variable_mods: tuple,  # tuple[VariableMod, ...]
    config: QuantConfig,
) -> dict[str, list[float]]:
    """Determine which residues are candidates for which modification masses.

    Cross-references Sage's variable_mods with the YAML config modification list.
    Returns {residue_char: [matching_config_masses]}.
    """
    candidates: dict[str, list[float]] = {}
    for vmod in sage_variable_mods:
        if vmod.key.residue is None:
            continue
        for config_mod in config.modifications:
            if config_mod.mass is None:
                continue
            if abs(vmod.mass - config_mod.mass) < config.mass_tolerance:
                candidates.setdefault(vmod.key.residue, []).append(config_mod.mass)
    return candidates


def find_candidate_sites(
    protein_sequences: dict[str, str],
    candidate_residues: dict[str, list[float]],
    site_filter_regex: str | None,
) -> dict[str, list[int]]:
    """Find all candidate sites across all proteins.

    Returns {protein_acc: sorted list of 1-based positions}.
    """
    result: dict[str, list[int]] = {}

    for acc, seq in protein_sequences.items():
        positions: set[int] = set()

        # Find positions with candidate residues
        for i, aa in enumerate(seq):
            if aa in candidate_residues:
                positions.add(i + 1)  # 1-based

        # Apply regex filter if provided
        if site_filter_regex and positions:
            regex_positions: set[int] = set()
            for m in re.finditer(site_filter_regex, seq):
                # Use start of group 1 if capture group exists, else start of match
                start = m.start(1) if m.lastindex else m.start()
                regex_positions.add(start + 1)  # 1-based
            positions &= regex_positions

        if positions:
            result[acc] = sorted(positions)

    return result


# ---------------------------------------------------------------------------
# Peptide-to-protein mapping
# ---------------------------------------------------------------------------


def _find_all_occurrences(haystack: str, needle: str) -> list[int]:
    """Find all 1-based start positions of needle in haystack."""
    positions = []
    start = 0
    while True:
        idx = haystack.find(needle, start)
        if idx == -1:
            break
        positions.append(idx + 1)  # 1-based
        start = idx + 1
    return positions


@dataclasses.dataclass
class ParsedPeptide:
    """A parsed LFQ peptide row with its modifications and metadata."""

    sage_peptide: str  # original Sage notation
    bare_sequence: str
    mods: list[ModInPeptide]  # variable mods only (static stripped)
    proteins: list[str]
    row_index: int  # index into the LFQ DataFrame


def parse_lfq_peptides(
    lfq_df: pl.DataFrame,
    static_mod_lookup: dict[str, set[float]],
    tolerance: float,
) -> list[ParsedPeptide]:
    """Parse all peptides from the LFQ DataFrame."""
    peptides_col = lfq_df["peptide"].to_list()
    proteins_col = lfq_df["proteins"].to_list()

    parsed: list[ParsedPeptide] = []
    for i, (pep_str, prot_str) in enumerate(zip(peptides_col, proteins_col)):
        bare_seq, mods = parse_sage_peptide(pep_str)
        mods = strip_static_mods(mods, static_mod_lookup, tolerance)
        proteins = [p.strip() for p in prot_str.split(";") if p.strip()]
        parsed.append(ParsedPeptide(
            sage_peptide=pep_str,
            bare_sequence=bare_seq,
            mods=mods,
            proteins=proteins,
            row_index=i,
        ))
    return parsed


# ---------------------------------------------------------------------------
# Core quantification
# ---------------------------------------------------------------------------


def _compute_stats(values: list[float]) -> tuple[float, float, float, float]:
    """Compute (mean, median, sem, stdev) from a list of values."""
    if not values:
        return (float("nan"), float("nan"), float("nan"), float("nan"))

    n = len(values)
    mean = sum(values) / n

    if n == 1:
        return (mean, mean, 0.0, 0.0)

    sorted_vals = sorted(values)
    if n % 2 == 0:
        median = (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2
    else:
        median = sorted_vals[n // 2]

    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    stdev = math.sqrt(variance)
    sem = stdev / math.sqrt(n)

    return (mean, median, sem, stdev)


def _compute_proportions_summed(
    group_peptides: list[tuple[str, list[float]]],
    mod_names: list[str],
) -> dict[str, float]:
    """Compute proportions by summing intensities across all samples first.

    Args:
        group_peptides: [(mod_name, [intensity_per_sample]), ...]
    Returns:
        {mod_name: proportion} — one value per mod for this group
    """
    totals_by_mod: dict[str, float] = defaultdict(float)
    for mod_name, intensities in group_peptides:
        totals_by_mod[mod_name] += sum(intensities)

    grand_total = sum(totals_by_mod.values())
    if grand_total == 0:
        return {}

    return {name: totals_by_mod.get(name, 0.0) / grand_total for name in mod_names}


def _compute_proportions_per_sample(
    group_peptides: list[tuple[str, list[float]]],
    mod_names: list[str],
    num_samples: int,
) -> dict[str, list[float]]:
    """Compute proportions independently per sample.

    Args:
        group_peptides: [(mod_name, [intensity_per_sample]), ...]
    Returns:
        {mod_name: [proportion_per_sample]} — multiple values per mod
    """
    result: dict[str, list[float]] = {name: [] for name in mod_names}

    for sample_idx in range(num_samples):
        totals_by_mod: dict[str, float] = defaultdict(float)
        for mod_name, intensities in group_peptides:
            totals_by_mod[mod_name] += intensities[sample_idx]

        grand_total = sum(totals_by_mod.values())
        if grand_total == 0:
            continue  # skip samples with no signal

        for name in mod_names:
            result[name].append(totals_by_mod.get(name, 0.0) / grand_total)

    return result


@dataclasses.dataclass
class _CoveringPeptide:
    """Internal: a peptide covering a candidate site with its mod state."""

    bare_sequence: str
    mod_name: str
    intensities: list[float]  # one per sample


def quantify_site(
    covering: list[_CoveringPeptide],
    mod_names: list[str],
    num_samples: int,
    sum_across_samples: bool,
) -> dict[str, ModStats]:
    """Quantify modification proportions at a single site.

    Groups peptides by bare_sequence, computes proportions per group,
    then aggregates statistics across groups.
    """
    # Group by bare sequence
    groups: dict[str, list[_CoveringPeptide]] = defaultdict(list)
    for cp in covering:
        groups[cp.bare_sequence].append(cp)

    # Collect individual proportion values across all groups
    all_proportions: dict[str, list[float]] = {name: [] for name in mod_names}

    for group_peps in groups.values():
        group_data = [(cp.mod_name, cp.intensities) for cp in group_peps]

        if sum_across_samples:
            props = _compute_proportions_summed(group_data, mod_names)
            if props:
                for name in mod_names:
                    all_proportions[name].append(props.get(name, 0.0))
        else:
            props = _compute_proportions_per_sample(group_data, mod_names, num_samples)
            for name in mod_names:
                all_proportions[name].extend(props.get(name, []))

    # Compute stats for each modification
    # Count unique peptide sequences per mod state
    peptides_per_mod: dict[str, set[str]] = {name: set() for name in mod_names}
    for cp in covering:
        peptides_per_mod[cp.mod_name].add(cp.bare_sequence)

    stats: dict[str, ModStats] = {}
    for name in mod_names:
        vals = all_proportions[name]
        mean, median, sem, stdev = _compute_stats(vals)
        stats[name] = ModStats(
            avg_proportion=mean,
            median_proportion=median,
            sem_proportion=sem,
            stdev_proportion=stdev,
            num_peptides=len(peptides_per_mod[name]),
            num_measurements=len(vals),
        )

    return stats


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def quantify_all_sites(
    lfq_df: pl.DataFrame,
    protein_sequences: dict[str, str],
    config: QuantConfig,
    sage_config: object,  # SageConfig from sagerpy
    sample_columns: list[str],
) -> list[SiteResult]:
    """Quantify all candidate PTM sites across all proteins.

    This is the main algorithm entry point.
    """
    # Build lookups
    static_mod_lookup = build_static_mod_lookup(sage_config.database.static_mods)
    candidate_residues = determine_candidate_residues(
        sage_config.database.variable_mods, config
    )

    if not candidate_residues:
        return []

    candidate_sites = find_candidate_sites(
        protein_sequences, candidate_residues, config.site_filter_regex
    )

    if not candidate_sites:
        return []

    # Parse all LFQ peptides
    parsed_peptides = parse_lfq_peptides(lfq_df, static_mod_lookup, config.mass_tolerance)

    # Extract sample intensity arrays from the DataFrame
    sample_data = lfq_df.select(sample_columns).to_numpy()

    # Build protein -> accession lookup for matching LFQ protein annotations to FASTA
    # The LFQ proteins column may use different accession styles than the FASTA
    fasta_acc_set = set(protein_sequences.keys())

    # For each protein with candidate sites, find covering peptides
    mod_names = [m.name for m in config.modifications]
    num_samples = len(sample_columns)
    results: list[SiteResult] = []

    # Build index: (protein_acc, position) -> list of _CoveringPeptide
    site_coverage: dict[tuple[str, int], list[_CoveringPeptide]] = defaultdict(list)

    for pp in parsed_peptides:
        intensities = sample_data[pp.row_index].tolist()

        for prot_acc in pp.proteins:
            # Match protein accession to FASTA
            if prot_acc not in fasta_acc_set:
                continue

            prot_seq = protein_sequences[prot_acc]
            if prot_acc not in candidate_sites:
                continue

            # Find where this peptide sits in the protein
            starts = _find_all_occurrences(prot_seq, pp.bare_sequence)
            if not starts:
                continue

            sites_for_protein = candidate_sites[prot_acc]

            for start in starts:
                end = start + len(pp.bare_sequence) - 1  # 1-based inclusive

                for site_pos in sites_for_protein:
                    if start <= site_pos <= end:
                        # Position in the bare peptide sequence (1-based)
                        pos_in_peptide = site_pos - start + 1
                        mod_def = get_mod_state_at_position(
                            pp.mods, pos_in_peptide, config
                        )
                        site_coverage[(prot_acc, site_pos)].append(
                            _CoveringPeptide(
                                bare_sequence=pp.bare_sequence,
                                mod_name=mod_def.name,
                                intensities=intensities,
                            )
                        )

    # Quantify each candidate site
    for acc, sites in sorted(candidate_sites.items()):
        prot_seq = protein_sequences[acc]
        for pos in sites:
            covering = site_coverage.get((acc, pos), [])
            if covering:
                mod_stats = quantify_site(
                    covering, mod_names, num_samples, config.sum_intensities_across_samples
                )
                total_peptides = len({cp.bare_sequence for cp in covering})
            else:
                # No coverage: all NaN
                mod_stats = {
                    name: ModStats(
                        avg_proportion=float("nan"),
                        median_proportion=float("nan"),
                        sem_proportion=float("nan"),
                        stdev_proportion=float("nan"),
                        num_peptides=0,
                        num_measurements=0,
                    )
                    for name in mod_names
                }
                total_peptides = 0

            results.append(SiteResult(
                protein=acc,
                position=pos,
                residue=prot_seq[pos - 1],
                total_peptides=total_peptides,
                mod_stats=mod_stats,
            ))

    return results
