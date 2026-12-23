#!/usr/bin/env python3
"""Qualify layer boundaries, independent features and focused public consumers."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
FEATURES = 'cpu,particles,categorical,networks,stochastic,serde,sparse'

def main():
    """Retain exact commands, exit status and source hashes; never rewrite an oracle."""
    output = Path(os.environ.get('STAGED_VERIFICATION_DIR', '/tmp/staged-physics-qualification'))
    output.mkdir(parents=True, exist_ok=True)
    commands = [
        ['cargo', 'fmt', '--check'],
        [sys.executable, 'tools/check_boundaries.py'],
        [sys.executable, 'tools/check_baselines.py'],
        ['cargo', 'check', '--locked', '--offline', '--no-default-features'],
    ]
    for family in ['particles', 'categorical', 'networks', 'stochastic', 'serde', 'sparse']:
        commands.append(['cargo', 'check', '--locked', '--offline', '--no-default-features', '--features', family])
    commands += [
        ['cargo', 'test', '--locked', '--offline', '--no-default-features', '--features', 'cpu', '--test', 'laws', '--', '--test-threads=1'],
        ['cargo', 'test', '--locked', '--offline', '--no-default-features', '--features', 'cpu,particles', '--lib', '--test', 'particles', '--', '--test-threads=1'],
        ['cargo', 'test', '--locked', '--offline', '--features', FEATURES, '--tests', '--', '--test-threads=1'],
        ['cargo', 'clippy', '--locked', '--offline', '--features', FEATURES, '--all-targets', '--', '-D', 'warnings'],
        ['cargo', 'doc', '--locked', '--offline', '--features', FEATURES, '--no-deps'],
        ['cargo', 'test', '--locked', '--offline', '--features', FEATURES, '--doc'],
        ['cargo', '+1.97.0', 'check', '--locked', '--offline', '--features', FEATURES],
        ['cargo', 'check', '--locked', '--offline', '--all-features'],
        ['cargo', 'doc', '--locked', '--offline', '--all-features', '--no-deps'],
    ]
    for example in ['law', 'particles', 'categorical', 'network']:
        commands.append(['cargo', 'run', '--locked', '--offline', '--features', FEATURES, '--example', example])
    records = []
    for index, command in enumerate(commands, 1):
        environment = os.environ.copy()
        environment['RUSTDOCFLAGS'] = '-D warnings'
        started = time.monotonic()
        with (output / f'{index:02d}.log').open('w') as log:
            result = subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        records.append({'index': index, 'command': command, 'exit_code': result.returncode, 'elapsed_seconds': time.monotonic() - started})
        (output / 'commands.json').write_text(json.dumps(records, indent=2) + '\n')
        print(f'{index}/{len(commands)} exit={result.returncode}: {" ".join(command)}', flush=True)
        if result.returncode:
            print((output / f'{index:02d}.log').read_text()[-16000:])
            raise SystemExit(result.returncode)
    inputs = sorted(list((ROOT / 'src').rglob('*.rs')) + list((ROOT / 'tests').rglob('*')) + list((ROOT / 'examples').glob('*.rs')))
    hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs if path.is_file()}
    for name in ['Cargo.toml', 'Cargo.lock']:
        hashes[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    (output / 'source-hashes.json').write_text(json.dumps(hashes, indent=2, sort_keys=True) + '\n')
    print(f'All {len(commands)} focused commands passed; source hashes recorded', flush=True)

if __name__ == '__main__':
    main()
