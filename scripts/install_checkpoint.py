"""Verify and install the bundled inference checkpoint; no training data needed."""
import hashlib
import json
from pathlib import Path
import zipfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()

def main():
    manifest = json.loads((ROOT/'configs/checkpoint.json').read_text())
    target = ROOT/manifest['path']
    if (ROOT/'external').is_symlink() and not (ROOT/'external').is_dir():
        raise RuntimeError('External storage link is unavailable')
    if target.exists():
        if digest(target) != manifest['sha256']:
            raise RuntimeError('Existing checkpoint differs; refusing to overwrite')
        print(f'Checkpoint ready: {target}'); return
    assets = json.loads((ROOT/'assets/assets.json').read_text())['knitnet_generator_36M.zip']
    target.parent.mkdir(parents=True, exist_ok=True)
    # Own temporary files inside the destination filesystem. Failed verification
    # leaves the installed model untouched and does not block a corrected retry.
    with tempfile.TemporaryDirectory(prefix='.install-', dir=target.parent) as staging:
        archive = Path(staging)/'checkpoint.zip'
        with archive.open('xb') as handle:
            for part in assets['parts']:
                path = ROOT/'assets'/part['name']
                if digest(path) != part['sha256']:
                    raise RuntimeError(f'Checkpoint part checksum mismatch: {path.name}')
                with path.open('rb') as source:
                    for block in iter(lambda: source.read(1024 * 1024), b''):
                        handle.write(block)
        if digest(archive) != assets['sha256']:
            raise RuntimeError('Archive checksum mismatch')
        temporary = Path(staging)/'checkpoint.pt'
        with zipfile.ZipFile(archive) as bundle:
            member = manifest['path']
            if member not in bundle.namelist():
                raise RuntimeError('Checkpoint member absent from archive')
            with bundle.open(member) as source, temporary.open('xb') as dest:
                for block in iter(lambda: source.read(1024 * 1024), b''):
                    dest.write(block)
        if digest(temporary) != manifest['sha256']:
            raise RuntimeError('Extracted checkpoint checksum mismatch')
        temporary.replace(target)
    print(f'Checkpoint ready: {target}')

if __name__ == '__main__':
    main()
