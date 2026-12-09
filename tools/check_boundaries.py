#!/usr/bin/env python3
"""Enforce the approved physical dependency direction, public facade and Rust layout."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {
    'native': {'native'},
    'state': {'state', 'native'},
    'law': {'law', 'state', 'native'},
    'interaction': {'interaction', 'law', 'state', 'native'},
    'evolution': {'evolution', 'interaction', 'law', 'state', 'native'},
    'observable': {'observable', 'law', 'state', 'native'},
    'model': {'model', 'evolution', 'interaction', 'observable', 'law', 'state', 'native'},
}

def roots(tree):
    """Collect first-level Rust crate imports, including grouped use syntax."""
    tree = tree.strip()
    if tree.startswith('{') and tree.endswith('}'):
        tree = tree[1:-1]
    depth = 0
    start = 0
    found = set()
    for offset, token in enumerate(tree + ','):
        if token == '{':
            depth += 1
        elif token == '}':
            depth -= 1
        elif token == ',' and depth == 0:
            entry = tree[start:offset].strip()
            match = re.match(r'([A-Za-z_]\w*)', entry)
            if match:
                found.add(match.group(1))
            start = offset + 1
    return found

def audit():
    """Reject upward references, backend imports and substantive facade definitions."""
    failures = []
    paths = sorted((ROOT / 'src').rglob('*.rs'))
    for path in paths:
        source = path.read_text()
        clean = re.sub(r'//[^\n]*|/\*.*?\*/', '', source, flags=re.S)
        relative = path.relative_to(ROOT / 'src')
        owner = relative.parts[0].removesuffix('.rs')
        if owner in ALLOWED:
            targets = set(re.findall(r'\bcrate::([A-Za-z_]\w*)', clean))
            for group in re.findall(r'\buse\s+crate::(\{.*?\})\s*;', clean, flags=re.S):
                targets |= roots(group)
            targets -= {'Error', 'ErrorKind', 'Result'}
            for target in sorted(targets - ALLOWED[owner]):
                failures.append(f'{relative}: {owner} imports forbidden {target}')
        for backend in ['staged_compute', 'cubecl', 'cubecl_cpu', 'rayon', 'physics_in_parallel']:
            if re.search(r'\b' + backend + r'\s*::', clean):
                failures.append(f'{relative}: implementation boundary leaks {backend}')
        if path.with_suffix('').is_dir() and re.search(r'\b(?:fn|struct|enum|trait|impl|const|static|macro_rules)\b', clean):
            failures.append(f'{relative}: same-named directory requires a thin facade')
        if owner not in {'lib', 'prelude'} and re.search(r'\bprelude::', clean):
            failures.append(f'{relative}: internal layer imports application prelude')
    manifest = (ROOT / 'Cargo.toml').read_text()
    dependencies = manifest.split('[dependencies]', 1)[1].split('\n[', 1)[0]
    names = set(re.findall(r'^([a-zA-Z0-9_-]+)\s*=', dependencies, re.M))
    if names != {'staged-math', 'num-traits'}:
        failures.append(f'unreviewed dependency set: {sorted(names)}')
    license_text = (ROOT / 'LICENSE').read_text()
    if 'MIT License' not in license_text or 'license = "MIT"' not in manifest:
        failures.append('repository and package must retain MIT licensing')
    if failures:
        raise SystemExit('\n'.join(failures))
    print(f'Layer direction, facade, dependency and MIT checks passed for {len(paths)} Rust files')

if __name__ == '__main__':
    audit()
