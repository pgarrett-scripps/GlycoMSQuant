"""YAML configuration loading and validation for GlycoMSQuant."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import yaml


@dataclasses.dataclass(frozen=True)
class ModificationDef:
    """A modification to quantify at candidate sites."""

    name: str
    mass: float | None  # None = Unmodified


@dataclasses.dataclass(frozen=True)
class SampleReplicate:
    """A biological/sample replicate composed of one or more technical replicates."""

    name: str
    technical_replicates: tuple[str, ...]  # sample column names to average


@dataclasses.dataclass(frozen=True)
class ConditionDef:
    """An experimental condition with its biological replicates."""

    name: str
    samples: tuple[SampleReplicate, ...]


@dataclasses.dataclass(frozen=True)
class ComparisonConfig:
    """Optional comparison section defining experimental conditions."""

    conditions: tuple[ConditionDef, ...]

    def all_sample_columns(self) -> set[str]:
        """Return all technical replicate column names referenced in the comparison."""
        cols: set[str] = set()
        for cond in self.conditions:
            for sample in cond.samples:
                cols.update(sample.technical_replicates)
        return cols


@dataclasses.dataclass(frozen=True)
class QuantConfig:
    """Configuration for PTM site quantification."""

    sage_dirs: tuple[Path, ...]
    output_dir: Path
    modifications: tuple[ModificationDef, ...]
    mass_tolerance: float
    q_value_threshold: float
    site_filter_regex: str | None
    sum_intensities_across_samples: bool
    comparison: ComparisonConfig | None

    @classmethod
    def from_yaml(cls, path: Path) -> QuantConfig:
        with open(path) as f:
            raw = yaml.safe_load(f)

        # Sage dirs
        sage_dirs_raw = raw.get("sage_dirs", [])
        if not sage_dirs_raw:
            raise ValueError("Config must contain at least one entry in sage_dirs")
        sage_dirs = tuple(Path(p) for p in sage_dirs_raw)

        # Output dir
        output_dir = Path(raw.get("output_dir", "."))

        # Modifications
        mods_raw = raw.get("modifications", [])
        if not mods_raw:
            raise ValueError("Config must contain at least one modification entry")

        mods = tuple(
            ModificationDef(
                name=m["name"],
                mass=m.get("mass"),
            )
            for m in mods_raw
        )

        unmod_count = sum(1 for m in mods if m.mass is None)
        if unmod_count != 1:
            raise ValueError(
                f"Config must have exactly one modification with mass: null (Unmodified), found {unmod_count}"
            )

        # Comparison (optional)
        comparison = None
        comp_raw = raw.get("comparison")
        if comp_raw is not None:
            conditions = []
            for cond_raw in comp_raw.get("conditions", []):
                samples = []
                for sample_raw in cond_raw.get("samples", []):
                    tech_reps = tuple(sample_raw.get("technical_replicates", []))
                    if not tech_reps:
                        raise ValueError(
                            f"Sample '{sample_raw['name']}' in condition "
                            f"'{cond_raw['name']}' has no technical_replicates"
                        )
                    samples.append(SampleReplicate(
                        name=sample_raw["name"],
                        technical_replicates=tech_reps,
                    ))
                if not samples:
                    raise ValueError(f"Condition '{cond_raw['name']}' has no samples")
                conditions.append(ConditionDef(
                    name=cond_raw["name"],
                    samples=tuple(samples),
                ))
            if len(conditions) < 2:
                raise ValueError("Comparison requires at least 2 conditions")
            comparison = ComparisonConfig(conditions=tuple(conditions))

        return cls(
            sage_dirs=sage_dirs,
            output_dir=output_dir,
            modifications=mods,
            mass_tolerance=raw.get("mass_tolerance", 0.01),
            q_value_threshold=raw.get("q_value_threshold", 0.01),
            site_filter_regex=raw.get("site_filter_regex"),
            sum_intensities_across_samples=raw.get("sum_intensities_across_samples", True),
            comparison=comparison,
        )

    @property
    def unmodified_def(self) -> ModificationDef:
        for m in self.modifications:
            if m.mass is None:
                return m
        raise ValueError("No Unmodified entry in config")  # pragma: no cover

    @property
    def mod_masses(self) -> tuple[float, ...]:
        return tuple(m.mass for m in self.modifications if m.mass is not None)

    def classify_mass(self, mass: float) -> ModificationDef | None:
        """Match a delta mass to a config modification, or None if no match."""
        for m in self.modifications:
            if m.mass is not None and abs(mass - m.mass) < self.mass_tolerance:
                return m
        return None
