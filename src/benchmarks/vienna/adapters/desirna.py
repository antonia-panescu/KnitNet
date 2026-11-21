"""DesiRNA released REMC adapter run under a frozen ViennaRNA 2.6.4 contract."""

from __future__ import annotations

import csv
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping

import RNA

from src.benchmarks.vienna.common import CellRecorder, SEARCH_SECONDS


def selected_knitnet_root(
    scratch_root: Path, cell: Mapping[str, Any], roots_path: Path | None = None
) -> str:
    """Return the best-ranked sequence among the 96 frozen KnitNet candidate roots for this target.

    Candidates are ranked by exact match, then pair Jaccard, then paired-position MCC.
    """
    path = roots_path or (
        scratch_root
        / "runtime/cells/knitnet_union37m/native_b96"
        / str(cell["dataset"])
        / f"seed_{cell['seed']}"
        / str(cell["target_id"]).replace(":", "_")
        / "roots.csv"
    )
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 96:
        raise RuntimeError("DesiRNA learned arm requires exactly 96 frozen KnitNet roots")
    best = max(
        rows,
        key=lambda row: (
            int(row["vienna_exact"]),
            float(row["pair_jaccard"]),
            float(row["paired_position_mcc"]),
            -int(row["sample_idx"]),
        ),
    )
    return best["generated_sequence"]


def run(
    cell: Mapping[str, Any],
    *,
    scratch_root: Path,
    search_seconds: float = SEARCH_SECONDS,
    knitnet_roots_path: Path | None = None,
) -> dict[str, Any]:
    """Run DesiRNA's released REMC search for one benchmark cell and return its outcome summary."""
    if cell["method"] != "desirna" or cell["arm"] not in ("native_60m", "knitnet_roots_60m"):
        raise RuntimeError("DesiRNA adapter received the wrong cell")
    if RNA.__version__ != "2.6.4":
        raise RuntimeError(f"DesiRNA requires ViennaRNA 2.6.4, observed {RNA.__version__}")
    output_dir = Path(str(cell["output_dir"]))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError("Refusing a nonempty DesiRNA output cell")
    output_dir.mkdir(parents=True, exist_ok=True)
    total_start = time.monotonic()
    RNA.params_load_RNA_Turner2004()
    RNA.cvar.temperature = 37.0
    RNA.cvar.dangles = 2
    source_root = scratch_root / "sources/desirna"
    sys.path.insert(0, str(source_root))
    import DesiRNA as source
    from utils import energy_scores, replica_exchange_monte_carlo as remc
    from utils import sequence_utils, stats_inputs_outputs as sio

    source.script_path = str(source_root)
    seed = int(cell["seed"])
    random.seed(2137 + seed)  # released CLI mapping from user seed
    target = str(cell["target_structure"])
    options = source.DesignOptions(
        "h131_input.txt",
        10,
        int(search_seconds),
        "off",
        150,
        10,
        "off",
        "2004",
        100,
        [("Ed-Epf", 1.0)],
        "on",
        "",
        seed,
        "off",
        "one",
        10,
        "",
        None,
        0.7,
        0.0,
        {},
        "off",
        "off",
        None,
        "off",
    )
    options.add_nt_perc({"A": 15, "C": 30, "G": 30, "U": 15})
    options.add_oligo_state("none")
    options.add_alt_ss("off")
    options.add_pks("off")
    options.add_rep_temps_shelfs(sequence_utils.get_rep_temps(options))
    options.add_outname("h131_desirna")
    input_file = sio.InputFile(str(cell["target_name"]), target, "N" * len(target))
    nt_list = source.initialize_simulation(input_file)
    previous = Path.cwd()
    try:
        os.chdir(output_dir)
        native_replicas = source.generate_sequences(nt_list, input_file, options)
    finally:
        os.chdir(previous)
    if cell["arm"] == "native_60m":
        replicas = native_replicas
        initial_source = "desirna_native_initialization"
    else:
        root = selected_knitnet_root(scratch_root, cell, knitnet_roots_path)
        replicas = []
        for index, temperature in enumerate(options.rep_temps_shelfs):
            item = energy_scores.score_sequence(root, input_file, options)
            item.get_replica_num(index + 1)
            item.get_temp_shelf(temperature)
            item.get_sim_step(0)
            replicas.append(item)
        initial_source = "desirna_knitnet_initialization"
    if len(replicas) != 10:
        raise RuntimeError("DesiRNA requires ten released temperature replicas")
    recorder = CellRecorder(
        output_dir=output_dir,
        identity={
            key: cell[key]
            for key in ("method", "arm", "dataset", "seed", "target_id", "target_name")
        },
        target_structure=target,
        horizon_seconds=search_seconds,
    )
    for item in replicas:
        recorder.observe(
            search_elapsed_seconds=0.0,
            sequence=item.sequence,
            predicted_structure=item.mfe_ss,
            energy_kcal_mol=None,
            logical_calls=0,
            physical_folds=0,
            model_forwards=0,
            source=initial_source,
        )
    setup_seconds = time.monotonic() - total_start
    stats = sio.Stats()
    search_start = time.monotonic()
    step = 0
    while not recorder.solved and time.monotonic() - search_start < search_seconds:
        stats.update_global_step()
        replicas, stats = remc.mutate_sequence_re(replicas, nt_list, stats, options, input_file)
        replicas, stats = remc.replica_exchange(replicas, stats, options)
        completed = time.monotonic() - search_start
        if completed > search_seconds:
            break
        step += 1
        calls = step * options.replicas * options.RE_attempt
        for item in replicas:
            item.get_sim_step(stats.step)
            event = recorder.observe(
                search_elapsed_seconds=completed,
                sequence=item.sequence,
                predicted_structure=item.mfe_ss,
                energy_kcal_mol=None,
                logical_calls=calls,
                physical_folds=calls,
                model_forwards=0,
                source=f"desirna_remc_step_{step}",
            )
            if event.exact:
                break
    return recorder.finalize(
        setup_seconds=setup_seconds,
        search_seconds=min(time.monotonic() - search_start, search_seconds),
        total_seconds=time.monotonic() - total_start,
    )
