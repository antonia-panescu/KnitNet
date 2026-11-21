"""Generate RNA sequences or optimize them against a chosen structural objective."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


def main():
    if len(sys.argv) > 1 and sys.argv[1] in {'evaluate', 'summarize', 'verify-data'}:
        from src.evaluation.cli import main as evaluate
        return evaluate()
    parser = argparse.ArgumentParser(description=__doc__, epilog='Paper commands: evaluate, summarize, verify-data.')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ['generate', 'design']:
        command = commands.add_parser(name)
        source = command.add_mutually_exclusive_group(required=True)
        source.add_argument('--structure', help='One target dot-bracket structure')
        source.add_argument('--targets', type=Path, help='CSV target manifest')
        command.add_argument('--output', type=Path, required=True, help='New output directory')
        command.add_argument('--samples', type=positive, default=96, help='Initial sequences per target')
        command.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
        command.add_argument('--threads', type=positive, default=4)
        command.add_argument('--batch-size', type=positive, default=8)
        command.add_argument('--steps', type=positive, default=32, help='Denoising steps per sample')
        command.add_argument('--config', type=Path)
        command.add_argument('--dry-run', action='store_true')
        if name == 'design':
            command.add_argument('--objective', choices=['rnss', 'vienna', '3d'], required=True)
            command.add_argument('--time-limit', '--budget-seconds', type=positive, help='Search seconds per target, excluding initialization')
            command.add_argument('--max-calls', type=positive, help='Total 2D logical oracle calls per target, including initial candidates')
            command.add_argument('--search-calls', type=positive, help='3D candidate evaluations after initialization (RNSS plus RhoFold each)')
            command.add_argument('--reward', help='Optional module:function(sequence, target_structure), larger is better')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a new output directory')
    if args.targets and not args.targets.is_file():
        parser.error('target manifest does not exist')
    if args.command == 'design' and args.objective == '3d':
        if args.structure or args.max_calls or args.reward:
            parser.error('3D uses --targets PDB manifest and --search-calls; --structure, --max-calls and --reward are 2D options')
        from src.design3d.config import load_config
        cfg = load_config(args.config or ROOT / 'configs/design3d/benchmark.yaml')
        cfg.update(custom_design=True, n_samples=args.samples)
        for key in ['knitnet', 'rhofold', 'ribonanza']:
            cfg[key].update(device=args.device, threads=args.threads)
        cfg['knitnet']['max_batch_size'] = args.batch_size
        cfg['knitnet']['strategies'] = [dict(name='custom', n_samples=args.samples, temperature=0.8,
                                            top_k=2, num_steps=args.steps)]
        cfg['search']['budget'] = args.search_calls or 2048
        cfg['search']['time_limit'] = args.time_limit
        if args.dry_run:
            print(json.dumps(cfg, indent=2)); return
        args.output.mkdir(parents=True)
        path = args.output / 'custom_config.json'
        path.write_text(json.dumps(cfg, indent=2))
        from src.design3d.__main__ import main as design3d
        return design3d(['run', '--config', str(path.resolve()), '--targets', str(args.targets.resolve()),
                         '--output', str(args.output.resolve())])
    if args.command == 'design':
        if args.search_calls:
            parser.error('--search-calls is for 3D; use --max-calls for 2D')
        if args.max_calls is None and args.time_limit is None:
            args.max_calls = 1000
        if args.max_calls is not None and args.max_calls < args.samples:
            parser.error('--max-calls must cover --samples initial evaluations; reduce --samples')
    if args.structure:
        rows = [dict(name='target', structure=args.structure)]
    else:
        with args.targets.open() as handle:
            rows = list(csv.DictReader(handle))
    if not rows or any(not r.get('name') or not r.get('structure') for r in rows):
        parser.error('2D CSV needs nonempty name,structure columns')
    if len({r['name'] for r in rows}) != len(rows):
        parser.error('target names must be unique')
    from src.search.structures import canonical_pair_set
    for row in rows:
        try:
            canonical_pair_set(row['structure'])
        except ValueError as error:
            parser.error(str(error))
        if len(row['structure']) > 512:
            parser.error('released generator supports targets up to 512 nucleotides')
        if args.command == 'design' and args.objective == 'vienna' and set(row['structure']) - set('.()'):
            parser.error('Vienna targets must be planar dot-bracket')
    cfg = json.loads((args.config or ROOT / 'configs/evaluation.json').read_text())
    for key in ['checkpoint', 'checkpoint_manifest']:
        path = Path(cfg[key]).expanduser()
        cfg[key] = str(path if path.is_absolute() else ROOT / path)
    cfg['checkpoint_sha256'] = json.loads(Path(cfg['checkpoint_manifest']).read_text())['sha256']
    cfg.update(seed=42, experiment_id='custom_design')
    cfg['search']['seed'] = 42
    cfg['generation'].update(batch_size=args.batch_size, num_steps=args.steps)
    if args.command == 'design':
        cfg['oracle'] = dict(engine='ribonanza' if args.objective == 'rnss' else 'vienna')
    if args.dry_run:
        print(json.dumps(dict(arguments={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                              targets=rows, config=cfg), indent=2)); return
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
        os.environ[name] = str(args.threads)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    asset = ROOT / 'external/Struct2SeQ'
    for name, value in dict(STRUCT2SEQ_DIR=asset, RIBONANZA_SS_WEIGHTS=asset/'RibonanzaNet-SS.pt',
                            RIBONANZA_CONFIG=asset/'test10_configs/pairwise.yaml').items():
        os.environ.setdefault(name, str(value))
    import torch
    torch.set_num_threads(args.threads)
    from src.evaluation.runner import generator, graph_item, sample_block
    from src.utils.reproducibility import set_deterministic_mode
    set_deterministic_mode(seed=42, warn_only=False)
    model, spec = generator(cfg['checkpoint'], cfg['checkpoint_sha256'], args.device)
    args.output.mkdir(parents=True)
    (args.output/'config.json').write_text(json.dumps(cfg, indent=2))
    with (args.output/'sequences.csv').open('x', newline='') as handle:
        fields = ['name','sample_index','sequence','structure'] if args.command == 'generate' else ['name','sequence','structure','predicted_structure','exact','jaccard','merit','oracle_calls','physical_calls','stop_reason']
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        results = []
        for index, row in enumerate(rows):
            if args.command == 'generate':
                item = graph_item(row, spec)
                sequences, _ = sample_block(model, item, cfg, row['name'], 0, n_samples=args.samples)
                for i, sequence in enumerate(sequences):
                    writer.writerow(dict(name=row['name'], sample_index=i, sequence=sequence, structure=row['structure']))
            else:
                from src.design import run_target
                result = run_target(args, cfg, row, args.output/f'target_{index:04d}', model, spec)
                results.append(result)
                best = result['best'] or {}
                writer.writerow({key: result.get(key, best.get(key, '')) for key in fields})
                (args.output/'summary.json').write_text(json.dumps(results, indent=2))
            handle.flush()
            print(f"{row['name']}: finished", flush=True)


if __name__ == '__main__':
    main()
