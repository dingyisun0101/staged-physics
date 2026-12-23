#!/usr/bin/env python3
"""Qualify current downstream cores against immutable saved scientific results.

Only current working sources are built. Legacy baseline producers are never built
or run, and no expectation is rewritten. Invoke under tools/limited_run.py.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tomllib
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
BASE = WORKSPACE / 'Physics-in-Parallel/tests/migration'
sys.path.insert(0, str(BASE))
import downstream as audit
import frozen


def snapshot(source, destination):
    """Copy build inputs; omit only bulky archived reports, never source/oracles."""
    destination.mkdir(parents=True)
    paths = subprocess.check_output(['git','ls-files','-z','--cached','--others','--exclude-standard'],cwd=source)
    fingerprint = hashlib.sha256()
    excluded = []
    for raw in sorted(set(paths.split(b'\0')) - {b''}):
        relative = Path(os.fsdecode(raw))
        if source.name == 'Physics-in-Parallel' and str(relative).startswith('crates/staged-math/docs/qualification/'):
            excluded.append(str(relative))
            continue
        original = source / relative
        if not original.exists() and not original.is_symlink(): continue
        target = destination / relative
        target.parent.mkdir(parents=True,exist_ok=True)
        if original.is_symlink():
            link = os.readlink(original);target.symlink_to(link);data=os.fsencode(link)
        else:
            shutil.copy2(original,target);data=target.read_bytes()
        fingerprint.update(raw+b'\0'+hashlib.sha256(data).digest())
    return {'revision':audit.revision(source),'build_inputs_sha256':fingerprint.hexdigest(),
            'excluded_archival_reports':len(excluded),
            'excluded_policy':'Only legacy crates/staged-math/docs/qualification/**; original files preserved',
            'dirty':bool(audit.run(['git','status','--porcelain'],source))}


def instrument_backend(project, app):
    """Test-only backend injection; never change a scientific equation or oracle."""
    if app != 'omni':
        instrument_injected_backend(project, app)
        return
    # Omni's existing instrumentation is intentionally unchanged.
    relative = 'src/physics/staged/definition.rs'
    path=project/relative
    content=path.read_text()
    if content.count('ExecutionContext::cpu()')!=1: raise RuntimeError('Expected one numerical context construction')
    path.write_text(content.replace('ExecutionContext::cpu()','crate::qualification_backend_context()'))
    lib=project/'src/lib.rs'
    lib.write_text(lib.read_text()+r'''
// Only in disposable qualification sources; no public product API is added.
#[doc(hidden)]
static QUALIFICATION_CONTEXTS: std::sync::OnceLock<std::sync::Mutex<Vec<staged_math::execution::ExecutionContext>>> = std::sync::OnceLock::new();
pub fn qualification_backend_context() -> staged_math::Result<staged_math::execution::ExecutionContext> {
    use staged_math::execution::{ExecutionContext, ExecutionMode};
    let mixed=std::env::var("PHYSICS_QUALIFICATION_BACKEND").as_deref()==Ok("mixed");
    let context=if mixed {ExecutionContext::builder().mode(ExecutionMode::Mixed).require_gpu().gpu_memory_limit_bytes(256*1024*1024).build()?}else{ExecutionContext::cpu()?};
    QUALIFICATION_CONTEXTS.get_or_init(Default::default).lock().unwrap().push(context.clone());
    Ok(context)
}
#[doc(hidden)]
pub fn qualification_backend_report() {
    for context in QUALIFICATION_CONTEXTS.get_or_init(Default::default).lock().unwrap().iter() {
        println!("PHYSICS_BACKEND_REPORT {:?}",context.report());
    }
}
''')


def instrument_injected_backend(project, app):
    """Add disposable launch/report helpers without rewriting numerical constructors."""
    relative = {'dses':'src/staged.rs','fandong':'core/src/transition.rs'}[app]
    content = (project/relative).read_text()
    if 'ExecutionContext::cpu()' in content or 'context: &ExecutionContext' not in content:
        raise RuntimeError('Expected a current caller-injected numerical constructor: '+app)
    lib = project/('core/src/lib.rs' if app=='fandong' else 'src/lib.rs')
    if 'QUALIFICATION_CONTEXTS' in lib.read_text():
        raise RuntimeError('Candidate is already instrumented')
    lib.write_text(lib.read_text()+r'''
// Disposable qualification only: one shared grant per probe, never a product API.
#[doc(hidden)]
static QUALIFICATION_CONTEXTS: std::sync::OnceLock<std::sync::Mutex<Vec<(staged_math::execution::ExecutionContext,u64)>>> = std::sync::OnceLock::new();
pub fn qualification_backend_context() -> staged_math::Result<staged_math::execution::ExecutionContext> {
    use staged_math::execution::{CpuResources, ExecutionContext, ExecutionMode};
    let started=std::time::Instant::now();
    let mixed=std::env::var("PHYSICS_QUALIFICATION_BACKEND").as_deref()==Ok("mixed");
    let context=if mixed {
        ExecutionContext::builder().mode(ExecutionMode::Mixed).require_gpu().gpu_memory_limit_bytes(256*1024*1024).build()?
    } else {
        ExecutionContext::cpu_with_resources(CpuResources::bounded(CpuResources::process()?.capacity())?,None)?
    };
    let setup_ns=started.elapsed().as_nanos() as u64;
    QUALIFICATION_CONTEXTS.get_or_init(Default::default).lock().unwrap().push((context.clone(),setup_ns));
    Ok(context)
}
#[doc(hidden)]
pub fn qualification_backend_report() {
    for (context,setup_ns) in QUALIFICATION_CONTEXTS.get_or_init(Default::default).lock().unwrap().iter() {
        println!("PHYSICS_BACKEND_SETUP_NS {setup_ns}");
        println!("PHYSICS_BACKEND_REPORT {:?}",context.report());
    }
}
''')


def replace_expected(content, before, after, count=1):
    """Fail closed when immutable template structure differs from the reviewed API port."""
    if content.count(before) != count:
        raise RuntimeError('Unexpected qualification template structure: '+before)
    return content.replace(before, after)


def adapt_candidate_template(template, app):
    """Port copied current-candidate calls only; all equations and oracles stay intact."""
    if app == 'omni':
        return template
    crate = {'dses':'dses_simulator','fandong':'fandong_core'}[app]
    template = replace_expected(template, 'fn downstream_qualification() {',
        'fn downstream_qualification() {\n        let context = '+crate+'::qualification_backend_context().unwrap();')
    if app == 'dses':
        template = replace_expected(template, 'fn make(sites: usize, rule: usize)',
            'fn make(context: &dses_simulator::ExecutionContext, sites: usize, rule: usize)')
        template = replace_expected(template, 'EcosystemEnsemble::new(vec![ecosystem], pairing())',
            'EcosystemEnsemble::new(context, vec![ecosystem], pairing())')
        template = replace_expected(template, 'RingReducer::new(config,', 'RingReducer::new(&context, config,')
        for before, after, count in [
            ('make(16_384, rule)', 'make(&context, 16_384, rule)', 2),
            ('make(257, rule)', 'make(&context, 257, rule)', 1),
            ('reducer.reduce(&ring, &counts)', 'reducer.reduce(&ring, &counts).unwrap()', 2),
            ('reducer.reduce(black_box(&ring), &counts)', 'reducer.reduce(black_box(&ring), &counts).unwrap()', 1),
        ]:
            template = replace_expected(template, before, after, count)
    else:
        template = replace_expected(template, 'fn make(side: usize, amplitude: Real)',
            'fn make(context: &fandong_core::ExecutionContext, side: usize, amplitude: Real)')
        template = replace_expected(template, 'System::from_states(graph, thresholds, initial)',
            'System::from_states(context, graph, thresholds, initial)')
        template = replace_expected(template, 'make(128, amplitude)', 'make(&context, 128, amplitude)', 2)
        template = replace_expected(template, 'make(9, amplitude)', 'make(&context, 9, amplitude)')
    return template


def validate_math_owner(metadata, declaration):
    """Require the exact version and immutable source selected by the physics owner."""
    packages = [package for package in metadata['packages'] if package['name']=='staged-math']
    declaration = {'version':declaration} if isinstance(declaration,str) else declaration
    expected = declaration['version']
    if len(packages)!=1 or not expected.startswith('=') or packages[0]['version']!=expected[1:]:
        raise RuntimeError('Qualification requires the physics owner\'s exact mathematical version')
    package = packages[0]
    source = package['source'] or ''
    if 'git' in declaration:
        revision = declaration.get('rev')
        parsed = urlsplit(source.removeprefix('git+'))
        actual_url = parsed._replace(query='',fragment='').geturl().rstrip('/').removesuffix('.git')
        expected_url = declaration['git'].rstrip('/').removesuffix('.git')
        if (not source.startswith('git+') or not revision or actual_url!=expected_url
                or parsed.fragment!=revision or parse_qs(parsed.query).get('rev')!=[revision]):
            raise RuntimeError('Qualification requires the physics owner\'s exact mathematical Git revision')
    elif not source.startswith('registry+'):
        raise RuntimeError('Qualification requires the declared registry mathematical owner')
    return {'manifest':package['manifest_path'],'version':package['version'],'source':source}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repos', nargs='+', choices=audit.REPOS, default=list(audit.REPOS))
    parser.add_argument('--workers', nargs='+', type=int, default=[1,4])
    parser.add_argument('--toolchain', default='1.97.0')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--include-large', action='store_true', help='also time and compare the saved representative final states')
    parser.add_argument('--keep-builds', action='store_true')
    parser.add_argument('--modes', nargs='+', choices=['trace','time'], default=['trace'])
    parser.add_argument('--backend', choices=['cpu','mixed'], default='cpu')
    parser.add_argument('--enable-cuda', action='store_true', help='compile identical CUDA-capable code for CPU and mixed comparisons')
    parser.add_argument('--local-math', action='store_true', help='qualify the current owner fix as a recorded source snapshot')
    parser.add_argument('--build-root', type=Path, help='reuse this marked disposable build location across rounds')
    args = parser.parse_args()
    available = sorted(os.sched_getaffinity(0))
    if any(count < 1 or count > len(available) for count in args.workers):
        parser.error('worker count exceeds the admitted CPU affinity')
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = (args.output or Path('/tmp') / ('physics-downstream-' + stamp)).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = frozen.load_manifest()
    frozen.verify_assets(manifest)
    report = {'runner_sha256':audit.digest(Path(__file__).read_bytes()),'baseline_manifest_sha256': audit.digest(frozen.MANIFEST.read_bytes()), 'old_source_built': False,
              'baseline_producer_executed': False, 'compiler': audit.run(['rustc', '+'+args.toolchain, '-Vv'], ROOT),
              'hardware': audit.run(['lscpu'], ROOT), 'release': {'opt_level':3,'lto':'fat','codegen_units':1,'fast_math':False},
              'dependency_policy':'Record the new pinned dependency graph; a new backend necessarily adds dependencies. Numerical expectations stay immutable.',
              'backend':args.backend, 'applications': {}}
    environment = frozen.build_environment()
    for app in args.repos:
        name, _, relative = audit.REPOS[app]
        work = (args.build_root or output) / ('build-' + app)
        if work.exists():
            if not (work/'.physics-audit-build').is_file(): raise RuntimeError('Refusing to replace an unmarked directory')
            shutil.rmtree(work)
        work.mkdir(parents=True)
        (work / '.physics-audit-build').write_text(stamp)
        project = work / name
        sources = {
            'application': snapshot(WORKSPACE / name, project),
            'physics': snapshot(ROOT, work / 'staged-physics'),
            'legacy_input_adapter': snapshot(WORKSPACE / 'Physics-in-Parallel', work / 'Physics-in-Parallel'),
        }
        if args.local_math:
            sources['math'] = snapshot(WORKSPACE/'staged-math',work/'staged-math')
        instrumented = app!='omni' or args.backend=='mixed' or args.enable_cuda
        if instrumented: instrument_backend(project,app)
        if app == 'omni' and (project / 'src/physics/runtime.rs').is_file():
            relative = 'src/physics/runtime.rs'
        original_template = (BASE / ('downstream-' + app + '.rs')).read_text()
        template = adapt_candidate_template(original_template,app)
        if instrumented:
            hook={'omni':'crate','dses':'dses_simulator','fandong':'fandong_core'}[app]
            template=template.replace('std::fs::write(',hook+'::qualification_backend_report();\n        std::fs::write(')
        audit.inject(project, app, relative, template, 'new')
        selection = ['--lib'] if app == 'omni' else ['--test','ensemble'] if app == 'dses' else ['-p','fandong-core','--test','core']
        command = ['cargo','+'+args.toolchain,'--config','patch.crates-io.physics_in_parallel.path="../Physics-in-Parallel"',
                   '--config','patch."https://github.com/dingyisun0101/staged-physics".staged-physics.path="../staged-physics"',
                   *(['--config','patch."https://github.com/dingyisun0101/staged-math".staged-math.path="../staged-math"'] if args.local_math else []),
                   *(['--config','patch.crates-io.staged-math.path="../staged-math"'] if args.local_math else []),
                   'test',*(['--features','staged-physics/cuda'] if args.backend=='mixed' or args.enable_cuda else []),'--release' ,'--offline','--no-run','--message-format=json'] + selection
        print('BUILD', app, flush=True)
        with (output / (app+'-build.log')).open('w') as log:
            built = subprocess.run(command,cwd=project,env=environment,stdout=subprocess.PIPE,stderr=log,text=True)
        # Cargo emits compiler diagnostics on stdout with --message-format=json.
        # Preserve them on failures as well as successful artifact discovery.
        (output / (app+'-build.jsonl')).write_text(built.stdout)
        if built.returncode:
            raise RuntimeError('Build failed; retained source and log at ' + str(output))
        binaries = [record['executable'] for line in built.stdout.splitlines() if (record:=json.loads(line)).get('reason')=='compiler-artifact' and record.get('executable') and record['profile']['test']]
        if len(binaries) != 1: raise RuntimeError('Expected exactly one probe executable')
        metadata=json.loads(audit.run(['cargo','+'+args.toolchain,*command[2:command.index('test')],'metadata','--offline','--locked','--format-version','1'],project))
        owners={}
        for package_name,directory in [('staged-physics','staged-physics'),('physics_in_parallel','Physics-in-Parallel')]+([('staged-math','staged-math')] if args.local_math else []):
            packages=[package for package in metadata['packages'] if package['name']==package_name]
            if len(packages)!=1 or Path(packages[0]['manifest_path']).parent.resolve()!=(work/directory).resolve():
                raise RuntimeError('Qualified owner differs from its captured working source: '+package_name)
            owners[package_name]={'manifest':packages[0]['manifest_path'],'version':packages[0]['version'],'source':packages[0]['source']}
        if not args.local_math:
            declaration=tomllib.loads((work/'staged-physics/Cargo.toml').read_text())['dependencies']['staged-math']
            owners['staged-math']=validate_math_owner(metadata,declaration)
        result = {'sources':sources,'qualified_owners':owners,'build_command':command,'template_sha256':audit.digest(template.encode()),
                  'original_template_sha256':audit.digest(original_template.encode()),
                  'cuda_enabled':args.backend=='mixed' or args.enable_cuda,
                  'context_policy':'existing Omni instrumentation' if app=='omni' else 'one shared native CPU/full mixed context per probe; backend setup separately reported outside model setup',
                  'timing_policy':'setup_ns and step_ns measure model construction and numerical stepping only; backend_setup_ns separately records shared context construction where instrumented',
                  'verification_policy':'final scientific snapshots, JSON serialization, decoding, hashing and frozen-result comparison occur outside setup_ns and step_ns; timings are not end-to-end verification latency',
                  'binary_path':binaries[0],'binary_sha256':audit.digest(Path(binaries[0]).read_bytes()),
                  'lock_sha256':audit.digest((project/'Cargo.lock').read_bytes()),
                  'external_dependencies_sha256':audit.digest(json.dumps(audit.dependencies(project/'Cargo.lock')).encode()),
                  'checks':[],'timings':[],'execution_reports':[]}
        report['applications'][app] = result
        (output/(app+'.Cargo.lock')).write_bytes((project/'Cargo.lock').read_bytes())
        test = ('physics::runtime::tests::' if app=='omni' and relative.endswith('runtime.rs') else 'physics::tests::' if app=='omni' else '')
        for workers in args.workers:
            # CPU admission and caller worker counts agree. Do not call a
            # four-CPU context a one-worker measurement.
            cpus = available[::2][:workers]
            if len(cpus) < workers: cpus = available[:workers]
            for precision in ['f32','f64']:
                modes = list(dict.fromkeys(args.modes + (['time'] if args.include_large else [])))
                for mode, repeats in [(mode,2 if mode=='trace' else 1) for mode in modes]:
                    for repeat in range(repeats):
                        label = f'{app}-{precision}-{workers}-{mode}-{repeat}'
                        destination = output/(label+'.json')
                        runtime = dict(environment,RAYON_NUM_THREADS=str(workers),AUDIT_MODE=mode,AUDIT_OUTPUT=str(destination),PHYSICS_QUALIFICATION_BACKEND=args.backend)
                        command = ['taskset','-c',','.join(map(str,cpus)),binaries[0],test+f'qualification_{precision}::downstream_qualification','--exact','--ignored','--nocapture']
                        with (output/(label+'.log')).open('w') as log:
                            subprocess.run(command,cwd=project,env=runtime,stdout=log,stderr=log,check=True)
                        lines=(output/(label+'.log')).read_text().splitlines()
                        backend_setup=[int(line.partition('PHYSICS_BACKEND_SETUP_NS ')[2]) for line in lines if 'PHYSICS_BACKEND_SETUP_NS ' in line]
                        if app!='omni' and len(backend_setup)!=1:
                            raise RuntimeError('Expected one separately timed shared candidate context')
                        result['execution_reports'].append({'label':label,
                            'reports':[line.partition('PHYSICS_BACKEND_REPORT ')[2] for line in lines if 'PHYSICS_BACKEND_REPORT ' in line],
                            'backend_setup_ns':backend_setup})
                        value = json.loads(destination.read_text())
                        compared = [{'case':case['case'],'final':case['final']} for case in value] if mode=='time' else value
                        expectation = manifest['downstream'][app]['results'][precision]['final' if mode=='time' else 'trace']
                        frozen.check_result(compared, expectation, label)
                        result['checks'].append({'precision':precision,'workers':workers,'affinity':cpus,'mode':mode,'repeat':repeat,'exact':True,'sha256':audit.digest(audit.canonical(compared))})
                        if mode=='time':
                            result['timings'].extend({'case':case['case'],'precision':precision,'workers':workers,'setup_ns':audit.summary([sample['setup_ns'] for sample in case['samples']]),'step_ns':audit.summary([sample['step_ns'] for sample in case['samples']])} for case in value)
                        (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
                        print('EXACT PASS', label, flush=True)
                        destination.unlink()
        if not args.keep_builds:
            shutil.rmtree(work)
            print('CLEAN', app, 'disposable source snapshots removed; shared compiler cache preserved',flush=True)
    frozen.verify_assets(manifest)
    print('All requested comparisons passed; all 19 original assets unchanged:', output/'report.json',flush=True)

if __name__ == '__main__':
    main()
