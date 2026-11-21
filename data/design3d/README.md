# Das-64 monomer 3D design targets

These are the 64 targets used for the paper's 3D design results. Each target is a
single-chain RNA with a continuous backbone and an experimental reference structure.

## Selection

1. Start from the test partition of gRNAde's Das split, conformer 0, counted as unique
   sequence records. This gives 98 targets.
2. Keep targets deposited as a single RNA chain, leaving 78.
3. Drop targets with a DSSR chain break, leaving 64.

Selection used deposition metadata only, never model outputs.

## Files

| File | Contents |
|---|---|
| `targets.csv` | Input manifest for `python -m src.design3d` (`target_id,pdb_path,chain_id,model`) |
| `pdb/` | One reference structure per target, rewritten as chain `A`, model 1 |
| `manifest.json` | Selection rule, upstream source hashes and, per target, the sequence, DSSR structure, C3′ scoring positions and PDB SHA-256 |

Target lengths range from 19 to 159 nucleotides. `python -m src.design3d prepare` on
`targets.csv` reproduces each target's sequence and DSSR structure in `manifest.json`.

The dot-bracket structure is a lossy projection of the 3D reference. Exact agreement in
2D is therefore a weak proxy for 3D accuracy.

## Attribution

The structures derive from the Protein Data Bank through RNASolo, as processed in
gRNAde's Das split. Cite those upstream sources when using these targets.
