"""Build isolated CPU dispatch controls. Leave the library and its dependencies unchanged."""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from small.build import digest, grant_controls, replace

BASE = "87ee8c849717bf42c552427de9e4bff139ee19b9"
ROOT = Path("target/w04-dispatch")
BINS = {"radial": "w04", "network": "network"}
VARIANTS = ("plain", "packed", "balanced", "trace")


def hashes():
    return {f"{v}/{b}": digest(ROOT / v / b) for v in VARIANTS for b in BINS.values()}


def instrument(src, driver):
    """Bracket just the joined gathers in both implementations."""
    shutil.copyfile(HERE / "probe.rs", src / "dispatch_probe.rs")
    with (src / "lib.rs").open("a") as f:
        f.write("\n#[doc(hidden)]\npub mod dispatch_probe;\n")
    for folder in ("src", "network"):
        main = driver / folder / "main.rs"
        replace(main, "let start = Instant::now();",
                "staged_physics::dispatch_probe::prepare();\n    let start = Instant::now();")
        replace(main, "file.flush()?;", "file.flush()?;\n    staged_physics::dispatch_probe::report();")
    staged = src / "radial.rs"
    replace(staged, "partitions.try_for_each(sum.totals, sites, |start, rows| {",
            """let pass = crate::dispatch_probe::Pass::start(
            sum.totals.len(), sites.get(), partitions.workers());
        let result = partitions.try_for_each(sum.totals, sites, |start, rows| {
            let _region = pass.enter(start / sites.get());""")
    replace(staged, "Ok(())\n        })\n    }",
            "Ok(())\n        });\n        pass.finish();\n        result\n    }")
    native = driver / "src/workers.rs"
    replace(native, "self.rows\n            .par_chunks_mut", """let pass =
            staged_physics::dispatch_probe::Pass::start(
                self.rows.len(), self.chunk, self.pool.current_num_threads());
        self.rows
            .par_chunks_mut""")
    replace(native, ".try_for_each(|(k, rows)| {",
            ".try_for_each(|(k, rows)| {\n                let _region = pass.enter(k);")
    replace(native, "})?;\n        for (i, row)", "})?;\n        pass.finish();\n        for (i, row)")


def build():
    if Path(os.environ["CARGO_TARGET_DIR"]).resolve() != (ROOT / "cargo").resolve():
        raise ValueError("use the dispatch target")
    tree = ROOT / "source"
    tree.mkdir(parents=True, exist_ok=False)
    files = ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "src", "examples",
             "verification/w04/Cargo.toml", "verification/w04/Cargo.lock",
             "verification/w04/network", "verification/w04/src"]
    raw = subprocess.check_output(["git", "archive", "--format=tar", BASE, *files])
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        archive.extractall(tree, filter="data")
    driver, src = tree / "verification/w04", tree / "src"
    grant_controls(driver)
    radial = src / "radial.rs"
    pristine = radial.read_bytes()
    marker = "let sites = region_rows(sum.totals.len(), partitions.workers());"
    for variant in VARIANTS:
        radial.write_bytes(pristine)
        if variant == "packed":
            # Make each original limited fold one contiguous callback.
            replace(radial, marker, marker + """
        let regions = sum.totals.len().div_ceil(sites.get());
        let rows = sites.get() * regions.div_ceil(partitions.workers());
        let sites = std::num::NonZeroUsize::new(rows).unwrap();""")
        elif variant == "balanced":
            replace(radial, marker, """let rows = sum.totals.len().div_ceil(partitions.workers());
        let sites = std::num::NonZeroUsize::new(rows).unwrap();""")
        elif variant == "trace":
            instrument(src, driver)
        subprocess.run(["cargo", "build", "--locked", "--offline", "--release", "--bins",
                        "--manifest-path", driver / "Cargo.toml"], check=True)
        (ROOT / variant).mkdir()
        for binary in BINS.values():
            shutil.copy2(ROOT / "cargo/release" / binary, ROOT / variant / binary)
    (ROOT / "binaries.json").write_text(json.dumps(hashes(), indent=2) + "\n")


if __name__ == "__main__":
    build()
