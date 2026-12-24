"""Test two private dispatchers and build matched W04 controls from pinned Git objects."""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dispatch"))
from build_dispatch import BINS, digest, grant_controls, instrument, replace

BASE = "989a4c12d3e73d31d6afcecf8351174ba15b1045"
COMPUTE = "8c8c99534577ce9be3923e9b950b81ab81a58158"
ROOT = Path("target/w04-explicit")
ENGINES = ("current", "join", "targeted")
BUILDS = ("plain", "trace")


def hashes():
    return {f"{e}/{v}/{b}": digest(ROOT / e / v / b)
            for e in ENGINES for v in BUILDS for b in BINS.values()}


def snapshot(repo, rev, tree, files):
    tree.mkdir(parents=True, exist_ok=False)
    raw = subprocess.check_output(["git", "-C", repo, "archive", "--format=tar", rev, *files])
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        archive.extractall(tree, filter="data")


def prepare():
    common = ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "src"]
    compute = ROOT / "compute"
    tree = ROOT / "source"
    snapshot("../staged-compute", COMPUTE, compute, [*common, "tests"])
    snapshot(".", BASE, tree, [*common, "examples", "verification/w04/Cargo.toml",
                               "verification/w04/Cargo.lock", "verification/w04/network",
                               "verification/w04/src"])
    driver = tree / "verification/w04"
    grant_controls(driver)
    url = "https://github.com/dingyisun0101/staged-compute"
    with (driver / "Cargo.toml").open("a") as out:
        out.write(f'\n[patch."{url}"]\nstaged-compute = {{ path = "../../../compute" }}\n')
    replace(driver / "Cargo.lock", f'source = "git+{url}?rev={COMPUTE}#{COMPUTE}"\n', "")
    return compute, tree, driver


def select(src, originals, engine):
    for name, text in originals.items():
        (src / name).write_text(text)
    if engine == "current":
        return
    if engine not in ENGINES:
        raise ValueError(engine)
    with (src / "lib.rs").open("a") as out:
        out.write('\n#[cfg(feature = "parallel")]\nmod explicit;\n')
        out.write('#[cfg(all(test, feature = "parallel"))]\nmod checks;\n')
    (src / "explicit.rs").write_text((HERE / "explicit.rs").read_text() + "\n"
                                    + (HERE / f"{engine}.rs").read_text())
    checks = (HERE / "checks.rs").read_text()
    if engine == "targeted":
        checks += "\n" + (HERE / "assignment.rs").read_text()
    (src / "checks.rs").write_text(checks)
    text = originals["transition.rs"]
    start = text.index("use rayon::prelude::*;\n        if self.limited && regions.len() > self.workers {")
    stop = text.index("\n        }\n        regions", start)
    replace(src / "transition.rs", text[start:stop], """if self.limited {
            return crate::explicit::dispatch(regions, self.workers, work);""")


def cargo(action, folder, *extra):
    subprocess.run(["cargo", action, "--offline", "--locked", "--release",
                    "--manifest-path", folder / "Cargo.toml", *extra], check=True, timeout=180)


def build():
    if Path(os.environ["CARGO_TARGET_DIR"]).resolve() != (ROOT / "cargo").resolve():
        raise ValueError("use the explicit dispatch target")
    compute, tree, driver = prepare()
    src = compute / "src"
    originals = {p: (src / p).read_text() for p in ("lib.rs", "transition.rs")}
    tests = ["-p", "staged-compute", "--features", "parallel", "--lib",
             "--test", "worker_ceiling", "--test", "partitions"]
    for engine in ENGINES[1:]:
        print("Checking", engine, flush=True)
        select(src, originals, engine)
        cargo("test", compute, *tests, "--", "--test-threads=1")
        cargo("clippy", compute, *tests, "--", "-D", "warnings")
    for variant in BUILDS:
        if variant == "trace":
            instrument(tree / "src", driver)
        for engine in ENGINES:
            print("Building", engine, variant, flush=True)
            select(src, originals, engine)
            cargo("build", driver, "--bins")
            output = ROOT / engine / variant
            output.mkdir(parents=True)
            for binary in BINS.values():
                shutil.copy2(ROOT / "cargo/release" / binary, output / binary)
    manifest = hashes()
    if len(set(manifest.values())) != len(manifest):
        raise ValueError("ambiguous builds")
    (ROOT / "binaries.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    build()
