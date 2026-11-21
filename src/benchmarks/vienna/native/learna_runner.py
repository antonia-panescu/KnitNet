#!/usr/bin/env python3
"""Run one official LEARNA-family policy and emit machine-readable episodes.

This file is instrumentation only.  Network, agent, environment, local-search,
restart, and checkpoint settings are constructed from the authors' released
execution scripts and executed by the pinned official source tree.
"""

import argparse
import json
import os
from pathlib import Path
import random
import sys
import time


READY_PREFIX = "H131_READY\t"
EVENT_PREFIX = "H131_EVENT\t"


def arguments():
    """Parse command-line arguments for one official LEARNA-family run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--method", choices=("learna", "meta_learna", "meta_learna_adapt"), required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--timeout", type=float, required=True)
    return parser.parse_args()


def emit(prefix, payload):
    """Print a JSON-encoded payload on one line, prefixed with the given marker."""
    print(prefix + json.dumps(payload, sort_keys=True, allow_nan=False), flush=True)


def main():
    """Run the requested LEARNA-family method against one target and emit episode events."""
    args = arguments()
    source_root = args.source_root.resolve()
    if not (source_root / "src/learna/design_rna.py").is_file():
        raise RuntimeError("Pinned LEARNA source tree is incomplete")
    sys.path.insert(0, str(source_root))

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ["PYTHONHASHSEED"] = str(args.seed)

    import numpy as np
    import tensorflow as tf
    import RNA

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.set_random_seed(args.seed)
    RNA.params_load_RNA_Turner2004()
    RNA.cvar.temperature = 37.0
    RNA.cvar.dangles = 2
    if getattr(RNA, "__version__", None) != "2.6.4":
        raise RuntimeError(f"LEARNA requires ViennaRNA 2.6.4, observed {RNA.__version__}")

    from src.learna import design_rna as official
    from src.learna.agent import AgentConfig, NetworkConfig
    from src.learna.environment import RnaDesignEnvironmentConfig

    if args.method == "learna":
        network = NetworkConfig(
            conv_sizes=[17, 5], conv_channels=[7, 18], embedding_size=3,
            fc_units=57, lstm_units=28, num_fc_layers=1, num_lstm_layers=1,
        )
        agent = AgentConfig(
            learning_rate=0.0005991629320464973, batch_size=126,
            entropy_regularization=6.762991409135427e-05, random_agent=False,
        )
        environment = RnaDesignEnvironmentConfig(
            mutation_threshold=5, reward_exponent=9.33503385734547,
            state_radius=32,
        )
        restore_path = None
        stop_learning = False
        restart_timeout = 1800
    else:
        network = NetworkConfig(
            conv_sizes=[11, 3], conv_channels=[10, 3], embedding_size=2,
            fc_units=52, lstm_units=3, num_fc_layers=1, num_lstm_layers=0,
        )
        agent = AgentConfig(
            learning_rate=6.442010833400271e-05, batch_size=123,
            entropy_regularization=0.00015087352506343337, random_agent=False,
        )
        environment = RnaDesignEnvironmentConfig(
            mutation_threshold=5, reward_exponent=8.932893783628236,
            state_radius=29,
        )
        restore_path = source_root / "models/ICLR_2019/224_0_1"
        stop_learning = args.method == "meta_learna"
        restart_timeout = 1800 if args.method == "meta_learna_adapt" else None

    def instrumented_episode_finished(timeout: float, stop_once_solved: bool):
        start = time.monotonic()
        emit(READY_PREFIX, {
            "method": args.method,
            "seed": args.seed,
            "vienna_version": RNA.__version__,
        })

        def episode_finished(runner):
            env = runner.environment
            candidate = env.design.primary
            predicted, energy = RNA.fold(candidate)
            elapsed = time.monotonic() - start
            reward = float(runner.episode_rewards[-1])
            emit(EVENT_PREFIX, {
                "search_elapsed_seconds": elapsed,
                "sequence": candidate,
                "predicted_structure": predicted,
                "energy_kcal_mol": float(energy),
                "reward": reward,
                "normalized_hamming_distance": float(
                    env.episodes_info[-1].normalized_hamming_distance
                ),
            })
            no_timeout = not timeout or elapsed < timeout
            stop_since_solved = stop_once_solved and predicted == args.target
            return not stop_since_solved and no_timeout

        return episode_finished

    official._get_episode_finished = instrumented_episode_finished
    official.design_rna(
        [args.target], timeout=args.timeout, restore_path=restore_path,
        stop_learning=stop_learning, restart_timeout=restart_timeout,
        network_config=network, agent_config=agent, env_config=environment,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
