#!/usr/bin/env python3
"""Verify retained reference assets without executing or rewriting old producers."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    """Hash exact stored bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    """Check the independent frozen particle oracle and optional full source archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path)
    args = parser.parse_args()
    fixture = ROOT / 'tests/fixtures/particle-trajectory.tsv'
    provenance = json.loads((fixture.parent / 'PROVENANCE.json').read_text())
    if digest(fixture) != provenance['extracted_sha256']:
        raise SystemExit('Frozen particle fixture bytes changed')
    rows = [[int(value) for value in row.split()] for row in fixture.read_text().splitlines()]
    if len(rows) != 100 or any(len(row) != 8 for row in rows):
        raise SystemExit('Frozen particle trajectory has invalid dimensions')
    network_provenance = json.loads((fixture.parent / 'FANDONG-PROVENANCE.json').read_text())
    for precision, record in network_provenance.items():
        network_fixture = fixture.parent / f'fandong-{precision}.tsv'
        if digest(network_fixture) != record['extracted_sha256']:
            raise SystemExit(f'Frozen Fandong {precision} fixture changed')
    if args.archive:
        source = args.archive / 'core.json.gz'
        if digest(source) != provenance['core_asset_sha256']:
            raise SystemExit('Original archived core asset changed')
        original = json.loads(gzip.decompress(source.read_bytes()))['particle-trajectory']
        if rows != [[value for group in row for value in group] for row in original]:
            raise SystemExit('Extracted trajectory differs from original oracle')
        for precision, record in network_provenance.items():
            source = args.archive / record['source_asset']
            if digest(source) != record['source_sha256']:
                raise SystemExit(f'Original Fandong {precision} source changed')
            original = json.loads(gzip.decompress(source.read_bytes()))
            expected = [f"{case} {row['iteration']} " + ''.join(str(value) for value in row['states'])
                        for case, item in enumerate(original) for row in item['states']]
            if (fixture.parent / f'fandong-{precision}.tsv').read_text().splitlines() != expected:
                raise SystemExit(f'Fandong {precision} extraction differs from original')
        manifest = json.loads((args.archive / 'manifest.json').read_text())
        checked = 0
        for name, asset in manifest['assets'].items():
            path = args.archive / name
            if not path.is_file() or digest(path) != asset['sha256']:
                raise SystemExit(f'Original asset changed or missing: {name}')
            checked += 1
        print(f'Original manifest asset records verified: {checked}')
    print('Frozen particle and both-precision Fandong references verified; no baseline producer executed')

if __name__ == '__main__':
    main()
