#!/usr/bin/env python3
"""IPknot-compatible client for a persistent RibonanzaNet-SS (RNSS) fold service."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import sys


def input_sequence(path: Path) -> str:
    """Read and validate the single RNA sequence in a MODENA predictor input file."""
    lines = [line.strip().upper().replace("T", "U") for line in path.read_text().splitlines()]
    candidates = [line for line in lines if line and not line.startswith(">")]
    if not candidates:
        raise RuntimeError("MODENA predictor input has no sequence")
    sequence = candidates[-1]
    if set(sequence) - set("ACGU"):
        raise RuntimeError("MODENA predictor input contains a non-RNA base")
    return sequence


def request(sequence: str) -> str:
    """Send ``sequence`` to the RNSS fold service over a Unix socket and return its structure."""
    socket_path = os.environ.get("H130_MODENA_RNSS_SOCKET", "")
    if not socket_path:
        raise RuntimeError("H130_MODENA_RNSS_SOCKET is required")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.connect(socket_path)
        client.sendall((json.dumps({"sequence": sequence}) + "\n").encode())
        response = b""
        while not response.endswith(b"\n"):
            block = client.recv(65536)
            if not block:
                raise RuntimeError("RNSS service closed without a response")
            response += block
    payload = json.loads(response)
    if payload.get("sequence") != sequence:
        raise RuntimeError("RNSS service sequence mismatch")
    structure = str(payload["structure"])
    if len(structure) != len(sequence):
        raise RuntimeError("RNSS service returned a length-mismatched structure")
    return structure


def main() -> int:
    """Read a FASTA input, fold it via the RNSS service, and print IPknot-style output."""
    if len(sys.argv) != 2:
        raise RuntimeError("usage: ipknot INPUT_FASTA")
    sequence = input_sequence(Path(sys.argv[1]))
    structure = request(sequence)
    print("> h130_rnss")
    print(sequence)
    print(structure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
