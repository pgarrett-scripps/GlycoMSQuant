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
class QuantConfig:
    """Configuration for PTM site quantification."""

    modifications: tuple[ModificationDef, ...]
    mass_tolerance: float
    q_value_threshold: float
    site_filter_regex: str | None
    sum_intensities_across_samples: bool

    @classmethod
    def from_yaml(cls, path: Path) -> QuantConfig:
        with open(path) as f:
            raw = yaml.safe_load(f)

        mods_raw = raw.get("modifications", [])
        if not mods_raw:
            raise ValueError("Config must contain at least one modification entry")

        mods = tuple(
            ModificationDef(
                name=m["name"],
                mass=m.get("mass"),  # None for Unmodified
            )
            for m in mods_raw
        )

        unmod_count = sum(1 for m in mods if m.mass is None)
        if unmod_count != 1:
            raise ValueError(
                f"Config must have exactly one modification with mass: null (Unmodified), found {unmod_count}"
            )

        return cls(
            modifications=mods,
            mass_tolerance=raw.get("mass_tolerance", 0.01),
            q_value_threshold=raw.get("q_value_threshold", 0.01),
            site_filter_regex=raw.get("site_filter_regex"),
            sum_intensities_across_samples=raw.get("sum_intensities_across_samples", True),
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
