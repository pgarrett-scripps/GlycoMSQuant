"""Simple FASTA file parser."""

from __future__ import annotations

from pathlib import Path


def _extract_accession(header: str) -> str:
    """Extract accession from a FASTA header line.

    Handles:
      >db|ACCESSION|name description   -> ACCESSION
      >ACCESSION description            -> ACCESSION
    """
    # Remove leading '>'
    header = header.lstrip(">").strip()
    if "|" in header:
        parts = header.split("|")
        if len(parts) >= 2:
            return parts[1].strip()
    # Simple format: take first whitespace-delimited token
    return header.split()[0] if header else header


def parse_fasta(path: Path) -> dict[str, str]:
    """Parse a FASTA file into {accession: sequence}.

    Sequences are uppercased with whitespace stripped.
    """
    proteins: dict[str, str] = {}
    current_acc: str | None = None
    current_seq: list[str] = []

    with open(path) as f:
        for line in f:
            line = line.rstrip("\n\r")
            if line.startswith(">"):
                if current_acc is not None:
                    proteins[current_acc] = "".join(current_seq).upper()
                current_acc = _extract_accession(line)
                current_seq = []
            else:
                current_seq.append(line.strip())

    if current_acc is not None:
        proteins[current_acc] = "".join(current_seq).upper()

    return proteins
