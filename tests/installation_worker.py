"""Run small real-model checks in a bounded subprocess."""
import sys
from pathlib import Path
from src.public_cli import main


def run(output, device):
    common = ['--threads', '2', '--device', device, '--steps', '4']
    cases = [
        ['generate', '--structure', '((((((....))))))', '--samples', '3',
         '--output', str(output/'generated')],
        # A deliberately impossible tiny-loop target exercises termination,
        # not RNA-design quality or any paper benchmark.
        ['design', '--objective', 'vienna', '--structure', '(())............',
         '--samples', '2', '--max-calls', '5', '--output', str(output/'search')],
        ['design', '--objective', 'vienna', '--structure', '(())............',
         '--samples', '2', '--max-calls', '2', '--output', str(output/'roots_only')],
    ]
    for arguments in cases:
        print(f'Checking {arguments[0]} -> {arguments[-1]}', flush=True)
        sys.argv = ['knitnet', *arguments, *common]
        main()


if __name__ == '__main__':
    run(Path(sys.argv[1]), sys.argv[2])
