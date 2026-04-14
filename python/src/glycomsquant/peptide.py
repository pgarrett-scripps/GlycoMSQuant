"""Sage peptide bracket-notation parsing and modification extraction."""

from __future__ import annotations

import dataclasses

from .config import ModificationDef, QuantConfig


@dataclasses.dataclass(frozen=True)
class ModInPeptide:
    """A modification at a specific position in a peptide's bare sequence."""

    position: int  # 1-based in bare sequence
    residue: str  # amino acid at that position
    mass: float  # delta mass


def parse_sage_peptide(peptide_str: str) -> tuple[str, list[ModInPeptide]]:
    """Parse a Sage bracket-notation peptide string.

    Example: "N[+203.079]CSHK" -> ("NCSHK", [ModInPeptide(1, "N", 203.079)])
    Example: "AC[+57.021]N[+2.988]SK" -> ("ACNSK", [ModInPeptide(2,"C",57.021), ModInPeptide(3,"N",2.988)])

    Returns:
        bare_sequence: peptide with all bracket annotations removed
        mods: list of modifications with 1-based positions in the bare sequence
    """
    mods: list[ModInPeptide] = []
    bare_chars: list[str] = []
    i = 0
    n = len(peptide_str)

    while i < n:
        ch = peptide_str[i]
        if ch == "[":
            # Find closing bracket
            j = peptide_str.index("]", i)
            mass_str = peptide_str[i + 1 : j]
            mass = float(mass_str.lstrip("+"))
            if mass_str.startswith("-"):
                mass = float(mass_str)
            # Modification applies to the preceding residue
            if bare_chars:
                pos = len(bare_chars)  # 1-based position of last residue
                residue = bare_chars[-1]
                mods.append(ModInPeptide(position=pos, residue=residue, mass=mass))
            i = j + 1
        elif ch.isalpha() and ch.isupper():
            bare_chars.append(ch)
            i += 1
        else:
            i += 1

    return "".join(bare_chars), mods


def strip_static_mods(
    mods: list[ModInPeptide],
    static_mod_masses: dict[str, set[float]],
    tolerance: float,
) -> list[ModInPeptide]:
    """Remove modifications that match a Sage static mod definition.

    Args:
        mods: parsed modifications from the peptide
        static_mod_masses: {residue: {mass, ...}} from Sage config static_mods
        tolerance: mass tolerance in Da
    """
    result = []
    for mod in mods:
        masses = static_mod_masses.get(mod.residue, set())
        is_static = any(abs(mod.mass - m) < tolerance for m in masses)
        if not is_static:
            result.append(mod)
    return result


def get_mod_state_at_position(
    mods: list[ModInPeptide],
    position: int,
    config: QuantConfig,
) -> ModificationDef:
    """Classify the modification state at a specific bare-sequence position.

    Returns the matching ModificationDef, or the Unmodified def if no mod at that position.
    """
    for mod in mods:
        if mod.position == position:
            matched = config.classify_mass(mod.mass)
            if matched is not None:
                return matched
    return config.unmodified_def


def build_static_mod_lookup(
    static_mods: tuple,  # tuple[StaticMod, ...]
) -> dict[str, set[float]]:
    """Build a {residue: {mass}} lookup from sagerpy StaticMod objects."""
    lookup: dict[str, set[float]] = {}
    for sm in static_mods:
        if sm.key.residue:
            lookup.setdefault(sm.key.residue, set()).add(sm.mass)
    return lookup
