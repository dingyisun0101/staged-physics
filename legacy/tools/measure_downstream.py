#!/usr/bin/env python3
"""Run three CPU/mixed measurement rounds on captured, qualified current sources.

Use after check_downstream.py --enable-cuda --keep-builds. Local math owner
snapshots are optional; ordinary qualification uses the physics owner's exact math pin. Every
measurement also compares the full saved scientific final state. No old producer
or expectation is built, executed or rewritten. Invoke under limited_run.py.
Model setup and stepping exclude final snapshots and JSON verification. Shared
backend context construction is recorded separately, where instrumented.
"""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / 'Physics-in-Parallel/tests/migration'
sys.path.insert(0, str(BASE))
import downstream as audit
import frozen


def main():
    """Reuse each captured source and identical executable for both placement modes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', action='append', required=True,
                        help='APP=check_downstream report.json, once per application')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, nargs='+', default=[1, 4])
    args = parser.parse_args()
    available = sorted(os.sched_getaffinity(0))
    if any(n < 1 or n > len(available) for n in args.workers):
        parser.error('worker count exceeds admitted affinity')
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = frozen.load_manifest()
    frozen.verify_assets(manifest)
    environment = frozen.build_environment()
    report = {'runner_sha256': audit.digest(Path(__file__).read_bytes()),
              'old_source_built': False, 'baseline_producer_executed': False,
              'baseline_manifest_sha256': audit.digest(frozen.MANIFEST.read_bytes()),
              'rounds': 3, 'applications': {}}
    for source in args.source:
        app, filename = source.split('=', 1)
        previous = json.loads(Path(filename).read_text())
        inputs = previous['applications'][app]
        work = Path(inputs['qualified_owners']['staged-physics']['manifest']).parent.parent
        project = work / audit.REPOS[app][0]
        if not (project.parent / '.physics-audit-build').is_file():
            raise RuntimeError('Expected marked retained qualification sources')
        if not inputs['execution_reports'] or not all(item['reports'] for item in inputs['execution_reports']):
            raise RuntimeError('Source was not instrumented for backend reporting')
        if 'staged-physics/cuda' not in inputs['build_command']:
            raise RuntimeError('CPU/mixed comparison requires check_downstream.py --enable-cuda')
        # Cargo confirms that the executable belongs to these captured sources;
        # a cache miss may rebuild the candidate, never the baseline producer.
        built = subprocess.run(inputs['build_command'], cwd=project, env=environment,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        (args.output / f'{app}-build.jsonl').write_text(built.stdout)
        (args.output / f'{app}-build.log').write_text(built.stderr)
        if built.returncode:
            raise RuntimeError(f'Candidate build failed: {app}; diagnostics retained')
        binaries = [record['executable'] for line in built.stdout.splitlines()
                    if (record := json.loads(line)).get('reason') == 'compiler-artifact'
                    and record.get('executable') and record['profile']['test']]
        if len(binaries) != 1:
            raise RuntimeError('Expected one qualified candidate executable')
        binary = Path(binaries[0])
        result = {'qualification_report_sha256': audit.digest(Path(filename).read_bytes()),
                  'source_report': inputs, 'binary_sha256': audit.digest(binary.read_bytes()),
                  'compiled_inputs': {str(p.relative_to(work)): audit.digest(p.read_bytes())
                                      for p in sorted(work.rglob('*')) if p.is_file()
                                      and (p.suffix == '.rs' or p.name in ['Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml'])},
                  'compiler': previous['compiler'], 'hardware': previous['hardware'],
                  'profile': previous['release'],
                  'context_policy':inputs.get('context_policy','existing captured instrumentation'),
                  'timing_policy':'setup_ns and step_ns measure model construction and numerical stepping only; backend_setup_ns separately records shared context construction where instrumented',
                  'verification_policy':'final scientific snapshots, JSON serialization, decoding, hashing and frozen-result comparison occur outside setup_ns and step_ns; timings are not end-to-end verification latency',
                  'measurements': []}
        report['applications'][app] = result
        prefix = 'physics::runtime::tests::' if app == 'omni' else ''
        for round_number in range(1, 4):
            # Alternate first mode to expose consistent ordering/warmup bias.
            modes = ['cpu', 'mixed'] if round_number % 2 else ['mixed', 'cpu']
            for mode in modes:
                for workers in args.workers:
                    cpus = available[::2][:workers]
                    if len(cpus) < workers:
                        cpus = available[:workers]
                    for precision in ['f32', 'f64']:
                        label = f'{app}-{round_number}-{mode}-{workers}-{precision}'
                        destination = args.output / (label + '.json')
                        runtime = dict(environment, RAYON_NUM_THREADS=str(workers),
                                       AUDIT_MODE='time', AUDIT_OUTPUT=str(destination),
                                       PHYSICS_QUALIFICATION_BACKEND=mode)
                        command = ['taskset', '-c', ','.join(map(str, cpus)), str(binary),
                                   prefix + f'qualification_{precision}::downstream_qualification',
                                   '--exact', '--ignored', '--nocapture']
                        with (args.output / (label + '.log')).open('w') as log:
                            subprocess.run(command, cwd=project, env=runtime,
                                           stdout=log, stderr=log, check=True)
                        value = json.loads(destination.read_text())
                        compared = [{'case': case['case'], 'final': case['final']} for case in value]
                        frozen.check_result(compared, manifest['downstream'][app]['results'][precision]['final'], label)
                        backend = [line.partition('PHYSICS_BACKEND_REPORT ')[2] for line in
                                   (args.output / (label + '.log')).read_text().splitlines()
                                   if 'PHYSICS_BACKEND_REPORT ' in line]
                        if not backend:
                            raise RuntimeError('Missing actual backend reports')
                        backend_setup = [int(line.partition('PHYSICS_BACKEND_SETUP_NS ')[2]) for line in
                            (args.output / (label + '.log')).read_text().splitlines()
                            if 'PHYSICS_BACKEND_SETUP_NS ' in line]
                        if app!='omni' and len(backend_setup)!=1:
                            raise RuntimeError('Expected one separately timed shared candidate context')
                        result['measurements'].append({
                            'round': round_number, 'backend': mode, 'workers': workers,
                            'precision': precision, 'affinity': cpus, 'exact': True,
                            'final_sha256': audit.digest(audit.canonical(compared)),
                            'backend_reports': backend,
                            'backend_setup_ns': backend_setup,
                            'cases': [{'case': case['case'],
                                       'setup_ns': audit.summary([s['setup_ns'] for s in case['samples']]),
                                       'step_ns': audit.summary([s['step_ns'] for s in case['samples']])}
                                      for case in value]})
                        (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
                        destination.unlink()
                        print('EXACT PASS', label, flush=True)
    frozen.verify_assets(manifest)
    print('Three rounds in each mode passed; original frozen assets unchanged', flush=True)


if __name__ == '__main__':
    main()
