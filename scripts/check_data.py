"""Verify the original attachment snapshot using only the standard library."""

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'solution' / 'results' / 'reproducibility_manifest.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', nargs='?', type=Path, default=ROOT / 'real_attachments')
    root = parser.parse_args().data_dir.expanduser().resolve()
    if not root.is_dir():
        parser.error(f'Attachment directory does not exist: {root}')

    entries = json.loads(MANIFEST.read_text(encoding='utf-8'))['input_files']
    failures = 0
    for entry in entries:
        attachment = root / entry['path']
        issue = None
        try:
            if attachment.stat().st_size != entry['bytes']:
                issue = 'size mismatch'
            else:
                digest = hashlib.sha256()
                with attachment.open('rb') as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b''):
                        digest.update(block)
                if digest.hexdigest() != entry['sha256']:
                    issue = 'SHA-256 mismatch'
        except OSError as error:
            issue = error.strerror
        if issue:
            print(f'{entry["path"]}: {issue}')
            failures += 1

    print(f'{len(entries) - failures}/{len(entries)} attachment files verified.')
    return int(failures != 0)


if __name__ == '__main__':
    raise SystemExit(main())
