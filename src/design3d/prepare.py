"""PDB chain extraction and DSSR projection with explicit residue provenance."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import time

from .common import (
    atomic_json,
    file_hash,
    fingerprint,
    safe_id,
    validate_sequence,
    write_csv,
    write_jsonl,
)


def _dbn_pairs(structure: str, length: int, uppercase_open: bool = True) -> frozenset:
    """Parse a dot-bracket string into a set of zero-based base-pair index tuples."""
    if len(structure) != length:
        raise ValueError("DSSR sequence and dot-bracket lengths differ")
    opening = "([{<" + (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if uppercase_open else "abcdefghijklmnopqrstuvwxyz"
    )
    closing = ")]}>" + (
        "abcdefghijklmnopqrstuvwxyz" if uppercase_open else "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    )
    stacks = {c: [] for c in opening}
    pairs = set()
    for i, char in enumerate(structure):
        if char in opening:
            stacks[char].append(i)
        elif char in closing:
            partner = opening[closing.index(char)]
            if not stacks[partner]:
                raise ValueError(f"Unbalanced DSSR dot-bracket at position {i}")
            pairs.add((stacks[partner].pop(), i))
        elif char != ".":
            raise ValueError(
                f"Unsupported DSSR dot-bracket symbol {char!r}; chain breaks are not joined"
            )
    if any(stacks.values()):
        raise ValueError("Unbalanced DSSR dot-bracket")
    return frozenset(pairs)


def validate_dbn(structure: str, length: int) -> None:
    """Validate a dot-bracket string, raising on imbalance or unsupported symbols."""
    _dbn_pairs(structure, length)


def knitnet_dbn(dssr_structure: str) -> str:
    """Translate DSSR's A...a letter layers to KnitNet's a...A convention.

    KnitNet's canonical src/utils/dotbracket.py uses lowercase opening letters.
    The four punctuation layers remain unchanged, and raw DSSR notation is saved.
    """
    projected = "".join(char.swapcase() if char.isalpha() else char for char in dssr_structure)
    raw_pairs = _dbn_pairs(dssr_structure, len(dssr_structure))
    projected_pairs = _dbn_pairs(projected, len(projected), uppercase_open=False)
    if raw_pairs != projected_pairs:
        raise ValueError("DSSR-to-KnitNet dot-bracket projection changed the base-pair set")
    return projected


def extract_chain(source: Path, destination: Path, chain_id: str, model: int) -> list[dict]:
    """Select one intact RNA chain and one coherent alternate label per residue.

    Shared blank-altloc atoms are retained. A residue's alternate label is chosen
    by mean occupancy, then atom coverage and label (A first). Atoms from another
    alternate are never borrowed to fill gaps in the selected conformation.
    """
    if source.suffix.lower() not in (".pdb", ".ent"):
        raise ValueError(
            "Initial preparation supports .pdb/.ent files; convert mmCIF explicitly first"
        )
    if len(chain_id) != 1 or model < 1:
        raise ValueError("chain_id must be one PDB character ('_' for blank), model must be >=1")
    chain = " " if chain_id == "_" else chain_id
    current_model = 1
    groups = {}
    chain_terminated = False
    for line in source.read_text().splitlines():
        if line.startswith("MODEL "):
            current_model = int(line[10:14].strip())
            continue
        if line.startswith("ENDMDL"):
            current_model = 0
            continue
        if (
            line.startswith("TER")
            and current_model == model
            and groups
            and (len(line) < 22 or line[21:22] == chain)
        ):
            chain_terminated = True
            continue
        if (
            not line.startswith(("ATOM  ", "HETATM"))
            or current_model != model
            or line[21:22] != chain
        ):
            continue
        if chain_terminated:
            raise ValueError(
                "Selected chain contains an internal TER break; fragments are not joined"
            )
        if len(line) < 54:
            raise ValueError("Truncated coordinate record")
        residue = (int(line[22:26].strip()), line[26:27].strip())
        atom = line[12:16].replace("*", "'")
        occ = float(line[54:60].strip() or 0)
        coordinates = [float(line[start : start + 8]) for start in (30, 38, 46)]
        if not all(math.isfinite(value) for value in [occ, *coordinates]) or occ < 0:
            raise ValueError(
                "Coordinate and occupancy values must be finite; occupancy must be nonnegative"
            )
        alt = line[16]
        group = groups.setdefault(residue, {})
        if (atom, alt) in group:
            raise ValueError(
                f"Duplicate atom/alternate label in residue {residue}: {atom.strip()}/{alt}"
            )
        group[(atom, alt)] = (occ, line[:12] + atom + " " + line[17:])
    if not groups:
        raise ValueError(f"No atoms in model {model}, chain {chain_id!r}")
    lines = []
    residues = []
    ribose_atoms = {"C1'", "C2'", "C3'", "C4'", "C5'", "O2'", "O3'", "O4'", "O5'"}
    canonical_names = {"A", "C", "G", "U", "I", "DA", "DC", "DG", "DT", "DU", "DI"}
    for key, group in groups.items():
        names = {value[1][17:20].strip() for value in group.values()}
        if len(names) != 1:
            raise ValueError(
                f"Alternate residue identities are unsupported at {key}: {sorted(names)}"
            )
        resname = names.pop()
        labels = {alt for _, alt in group if alt != " "}

        def alternate_rank(label):
            occupancies = [value[0] for (_, alt), value in group.items() if alt == label]
            return (
                sum(occupancies) / len(occupancies),
                len(occupancies),
                label == "A",
                -ord(label),
            )

        alternate = max(labels, key=alternate_rank) if labels else " "
        atom_order = dict.fromkeys(atom for atom, _ in group)
        selected = {
            atom: group.get((atom, alternate), group.get((atom, " "))) for atom in atom_order
        }
        selected = {atom: value for atom, value in selected.items() if value is not None}
        atoms = {atom.strip() for atom in selected}
        all_atoms = {atom.strip() for atom, _ in group}
        is_nucleotide = bool(resname in canonical_names or all_atoms & ribose_atoms)
        if is_nucleotide:
            residues.append(
                {
                    "resnum": key[0],
                    "insertion_code": key[1],
                    "resname": resname,
                    "chain_id": chain_id,
                    "selected_altloc": alternate.strip(),
                    "c3_present": "C3'" in atoms,
                    "o2_present": "O2'" in atoms,
                }
            )
        lines.extend(value[1] for value in selected.values())
    if not residues:
        raise ValueError("Selected chain contains no nucleotide C3' atoms")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\nTER\nEND\n")
    return residues


def parse_dssr(data: dict, residues: list[dict], chain_id: str) -> tuple[str, str, list[dict]]:
    """Extract the sequence, DSSR dot-bracket structure and residue mapping from DSSR output.

    Cross-checks DSSR's nucleotide count, order, chain identity and base pairing against
    the residues extracted directly from the source PDB and raises if they disagree.

    Returns:
        The nucleotide sequence, its DSSR-notation dot-bracket structure, and a
        per-residue mapping that merges DSSR and PDB provenance.
    """
    if not isinstance(data, dict):
        raise ValueError("DSSR JSON must be an object")
    nts = data.get("nts", [])
    if not isinstance(nts, list) or not nts or not all(isinstance(nt, dict) for nt in nts):
        raise ValueError("DSSR did not identify nucleotides")
    if len(nts) != len(residues):
        raise ValueError(
            "DSSR nucleotide count differs from reference C3' residue count; inspect missing atoms/residues"
        )
    if not all(isinstance(nt.get("nt_code"), str) and len(nt["nt_code"]) == 1 for nt in nts):
        raise ValueError("DSSR nucleotide codes must be single letters")
    sequence = "".join(nt["nt_code"].upper() for nt in nts)
    validate_sequence(sequence)
    # Inspect the global representation even when per-nt dbn is available:
    # per-nt fields cannot represent separators between chain fragments.
    dbn_section = data.get("dbn", {})
    if not isinstance(dbn_section, dict):
        raise ValueError("DSSR dbn must be an object")
    dbn = dbn_section.get("all_chains")
    break_before_positions = set()
    if dbn is not None:
        if not isinstance(dbn, dict) or not all(
            isinstance(dbn.get(field), str) for field in ("bseq", "sstr")
        ):
            raise ValueError("DSSR global dbn requires bseq and sstr strings")
        raw_bseq, raw_structure = dbn["bseq"], dbn["sstr"]
        if "+" in raw_bseq or "+" in raw_structure:
            raise ValueError("Unsupported DSSR '+' chain separator")

        def flatten(value: str) -> tuple[str, list[int]]:
            flattened = []
            boundaries = []
            for char in value:
                if char == "&":
                    boundaries.append(len(flattened) + 1)
                else:
                    flattened.append(char)
            return "".join(flattened), boundaries

        flat_bseq, bseq_breaks = flatten(raw_bseq)
        flat_structure, structure_breaks = flatten(raw_structure)
        if bseq_breaks != structure_breaks:
            raise ValueError("DSSR sequence and structure chain separators differ")
        if flat_bseq.upper() != sequence:
            raise ValueError("DSSR global sequence disagrees with nucleotide order")
        validate_dbn(flat_structure, len(sequence))
        break_before_positions = set(bseq_breaks)
    # Per-nucleotide dbn preserves DSSR's extended pseudoknot notation and order.
    if all(isinstance(nt.get("dbn"), str) and len(nt["dbn"]) == 1 for nt in nts):
        structure = "".join(nt["dbn"] for nt in nts)
        if dbn is not None and structure != flat_structure:
            raise ValueError("DSSR per-nucleotide and global dot-bracket disagree")
    else:
        structure = flat_structure if dbn is not None else ""
    validate_dbn(structure, len(sequence))
    mapping = []
    for i, (nt, residue) in enumerate(zip(nts, residues)):
        nt_type = nt.get("nt_type", "RNA").upper()
        if nt_type != "RNA" and not (
            nt_type == "DNA"
            and residue["resname"] in {"A", "C", "G", "U", "N"}
            and nt["nt_code"].upper() in "ACGU"
        ):
            raise ValueError("Selected nucleotide is not supported as RNA")
        if str(nt.get("chain_name", "")).strip() != ("" if chain_id == "_" else chain_id):
            raise ValueError("DSSR nucleotide chain differs from requested chain")
        if int(nt["nt_resnum"]) != residue["resnum"] or nt.get("nt_name") != residue["resname"]:
            raise ValueError("DSSR order/residue identity differs from extracted PDB order")
        chain_name = "" if chain_id == "_" else chain_id
        # DSSR's nt_id preserves an insertion code as ^X after the residue
        # number. Numeric residue identity alone cannot distinguish 12/12A.
        name = re.escape(residue["resname"])
        insertion = (
            (r"\^" + re.escape(residue["insertion_code"])) if residue["insertion_code"] else ""
        )
        identifier = (
            re.escape(chain_name)
            + r"\."
            + "(?:"
            + name
            + r"|\["
            + name
            + r"\])"
            + re.escape(str(residue["resnum"]))
            + insertion
        )
        if re.fullmatch(identifier, str(nt.get("nt_id", ""))) is None:
            raise ValueError("DSSR nucleotide ID/insertion code differs from extracted PDB residue")
        mapping.append(
            {
                **residue,
                "sequence_index": i,
                "reference_index": i + 1,
                "nt_id": nt["nt_id"],
                "native_base": sequence[i],
                "is_modified": bool(nt.get("is_modified", False)),
                "dssr_nt_type": nt_type,
                "dssr_chain_break_before": (i + 1) in break_before_positions,
            }
        )
    return sequence, structure, mapping


def prepare_targets(config: dict, resume: bool = False, retry_failed: bool = False) -> list[dict]:
    """Prepare 3D targets from a manifest: extract chains, run DSSR and record results.

    Reads target_id/pdb_path/chain_id (and optional model) rows from the manifest, extracts
    each requested PDB chain, runs DSSR on it, and writes a per-target JSON record plus
    combined targets.jsonl/targets.csv summaries under the output directory.

    Args:
        config: Resolved workflow configuration, including ``manifest``, ``output_dir``
            and the ``dssr`` section.
        resume: Reuse a previous output directory instead of requiring a fresh one.
        retry_failed: Re-attempt targets that previously failed to prepare. Requires ``resume``.

    Returns:
        One record per manifest row, including status and, when successful, prepared paths.
    """
    if retry_failed and not resume:
        raise ValueError("retry_failed requires resume")
    manifest = Path(config["manifest"])
    root = Path(config["output_dir"]).resolve()
    with manifest.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"target_id", "pdb_path", "chain_id"}.issubset(reader.fieldnames or []):
            raise ValueError("Manifest requires target_id,pdb_path,chain_id (optional model)")
        inputs = list(reader)
    if not inputs:
        raise ValueError("Manifest contains no targets")
    ids = [safe_id(row["target_id"]) for row in inputs]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate target_id in manifest")
    executable = shutil.which(config["dssr"]["executable"])
    if not executable:
        raise FileNotFoundError(f"DSSR executable not found: {config['dssr']['executable']}")
    tool_hash = file_hash(Path(executable))
    records = []
    for index, row in enumerate(inputs):
        target_dir = root / "preparation" / row["target_id"]
        target_dir.mkdir(parents=True, exist_ok=True)
        source = Path(row["pdb_path"]).expanduser()
        source = (source if source.is_absolute() else manifest.parent / source).resolve()
        signature = fingerprint(
            {
                "input": row,
                "source": file_hash(source) if source.is_file() else None,
                "dssr": tool_hash,
                "dssr_config": config["dssr"],
                "module": file_hash(Path(__file__)),
                "common": file_hash(Path(__file__).with_name("common.py")),
            }
        )
        artifact = target_dir / "target.json"
        if artifact.exists():
            previous = json.loads(artifact.read_text())
            if not resume:
                raise FileExistsError(f"{artifact} exists; use --resume or a new output directory")
            if previous.get("signature") != signature:
                raise ValueError(
                    f"Preparation inputs changed for {row['target_id']}; use a new output directory"
                )
            if previous["status"] == "prepared" or not retry_failed:
                for field in ("reference_pdb", "residue_map_path", "dssr_json"):
                    if previous["status"] == "prepared" and not Path(previous[field]).is_file():
                        raise FileNotFoundError(
                            f"Missing cached preparation artifact: {previous[field]}"
                        )
                    if previous["status"] == "prepared" and file_hash(
                        Path(previous[field])
                    ) != previous["artifact_hashes"].get(field):
                        raise ValueError(f"Cached preparation artifact changed: {previous[field]}")
                previous["global_target_index"] = index
                records.append(previous)
                continue
        record = {
            "target_id": row["target_id"],
            "global_target_index": index,
            "source_pdb": str(source),
            "chain_id": row["chain_id"],
            "model": row.get("model") or 1,
            "status": "prepare_failed",
            "sequence": "",
            "structure": "",
            "signature": signature,
        }
        start = time.monotonic()
        try:
            record["model"] = int(record["model"])
            reference = target_dir / "reference.pdb"
            residues = extract_chain(source, reference, row["chain_id"], record["model"])
            dssr_json = target_dir / "dssr.json"
            dssr_json.unlink(missing_ok=True)
            command = [executable, f"--input={reference}", "--json", f"--output={dssr_json}"]
            with (target_dir / "dssr.log").open("w") as log:
                subprocess.run(
                    command,
                    cwd=target_dir,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=config["dssr"].get("timeout_sec", 300),
                )
            sequence, dssr_structure, mapping = parse_dssr(
                json.loads(dssr_json.read_text()), residues, row["chain_id"]
            )
            structure = knitnet_dbn(dssr_structure)
            for residue in mapping:
                position = residue["sequence_index"]
                residue.update(
                    dotbracket_symbol_dssr=dssr_structure[position],
                    dotbracket_symbol_knitnet=structure[position],
                )
            mapping_path = target_dir / "residue_map.json"
            atomic_json(mapping_path, mapping)
            record.update(
                status="prepared",
                sequence=sequence,
                structure=structure,
                dssr_structure=dssr_structure,
                structure_notation="knitnet_lowercase_open",
                reference_pdb=str(reference),
                residue_map_path=str(mapping_path),
                dssr_json=str(dssr_json),
                reference_sha256=file_hash(reference),
                error=None,
            )
            record["scoring_c3_positions_1based"] = [
                residue["reference_index"] for residue in mapping if residue.get("c3_present", True)
            ]
            record["scoring_c3_coverage"] = len(record["scoring_c3_positions_1based"]) / len(
                mapping
            )
            record["dssr_chain_break_before_positions_1based"] = [
                residue["reference_index"]
                for residue in mapping
                if residue["dssr_chain_break_before"]
            ]
            record["dssr_chain_break_policy"] = (
                "remove_ampersand_preserve_residue_order_and_base_pairs"
            )
            record["dssr_dna_labeled_positions_1based"] = [
                residue["reference_index"]
                for residue in mapping
                if residue["dssr_nt_type"] == "DNA"
            ]
            record["dssr_dna_label_policy"] = "accept_ACGUN_RNA_source_residue_without_T_and_record"
            record["artifact_hashes"] = {
                field: file_hash(Path(record[field]))
                for field in ("reference_pdb", "residue_map_path", "dssr_json")
            }
        except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        record["preparation_time_sec"] = time.monotonic() - start
        atomic_json(artifact, record)
        records.append(record)
    write_jsonl(root / "targets.jsonl", records)
    write_csv(
        root / "targets.csv",
        [{**r, "name": r["target_id"]} for r in records if r["status"] == "prepared"],
        ["name", "sequence", "structure", "reference_pdb", "chain_id"],
    )
    return records
