"""Download and verify the exact published adapter (standard library only)."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=['sft', 'dpo', 'all'], default='dpo')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    variants = ['sft', 'dpo'] if args.variant == 'all' else [args.variant]
    for variant in variants:
        info = manifest['adapters'][variant]
        destination = ROOT / variant / 'adapter_model.safetensors'
        if destination.exists() and sha256(destination) == info['sha256']:
            print(f'{variant}: already verified')
            continue
        url = (f"https://github.com/{manifest['repository']}/releases/download/"
               f"{manifest['release_tag']}/{info['asset']}")
        temporary = destination.with_suffix('.download')
        try:
            urllib.request.urlretrieve(url, temporary)
            if temporary.stat().st_size != info['bytes'] or sha256(temporary) != info['sha256']:
                raise RuntimeError(f'{variant}: checksum mismatch; existing model preserved')
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        print(f'{variant}: downloaded and verified')


if __name__ == '__main__':
    main()
