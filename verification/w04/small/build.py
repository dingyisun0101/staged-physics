"""Build only from a pinned snapshot, leaving the measured checkout untouched."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
BASE = "036392e64b6ad9a52a0eef6f2e719e5290bbc35d"
ROOT = Path("target/w04-small")
VARIANTS = {"eight": 8, "four": 4, "single": 16, "timed": 8}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace(path, old, new):
    """Reject ambiguous or stale probe locations before compiling anything."""
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f"expected exactly one {old!r} in {path}")
    path.write_text(text.replace(old, new))


def instrument(src, driver):
    """Measure corresponding spans without changing either engine's data flow."""
    shutil.copyfile(HERE / "probe.rs", src / "small_probe.rs")
    with (src / "lib.rs").open("a") as f:
        f.write("\n#[doc(hidden)]\npub mod small_probe;\n")
    for path, owner, start, order_end, contact, springs, boundary in [
        (src / "network_dynamics.rs", "crate", "let state = Particles::bound(x, v, m)",
         "let next = rk", "forces.radial.apply_host", "sum.connections(&forces",
         "let state = Particles::<D>::bound"),
        (driver / "network/cpu.rs", "staged_physics", "let state = Particles::new",
         "let next = self.rk.advance", "if let Some(workers) = &mut self.workers",
         "sum.connections(&self.space", "if let Some(update) = self.links.resolve"),
    ]:
        def before(marker, code):
            replace(path, marker, code + "\n" + marker)
        before(start, f"use {owner}::small_probe::{{Phase, Span}};\n"
                      "let ordering = Span::start(Phase::Order);")
        before(order_end, "drop(ordering);")
        before(contact, "let contact = Span::start(Phase::Contact);")
        before(springs, "drop(contact);\nlet _springs = Span::start(Phase::Springs);")
        before(boundary, f"let _boundary = {owner}::small_probe::Span::start({owner}::small_probe::Phase::Boundary);")
        if owner == "staged_physics":
            before("self.t += DT;", "drop(_boundary);")
    replace(driver / "network/main.rs", "    file.flush()?;",
            "    file.flush()?;\n    staged_physics::small_probe::report();")


def grant_controls(driver):
    """Compare identical two/three-worker rankings under a smaller physical pool."""
    for folder in ("src", "network"):
        for name in ("main.rs", "staged.rs"):
            replace(driver / folder / name, '"shared2" | "shared3"',
                    '"exact2" | "exact3" | "shared2" | "shared3"')
    cost = driver / "src/cost.rs"
    replace(cost, "impl Grant {", """fn capacity(mode: &str) -> usize {
    match mode {
        "exact2" => 2,
        "exact3" => 3,
        _ => super::workers::COUNT,
    }
}

impl Grant {""")
    replace(cost, "grant_cpu_profiles(super::workers::COUNT.", "grant_cpu_profiles(capacity(mode).")
    replace(cost, "if max != Some(super::workers::COUNT)", "if max != Some(capacity(mode))")
    replace(cost, "super::workers::COUNT\n        };", "capacity(mode)\n        };")
    for n in (2, 3):
        replace(cost, f'"shared{n}" =>', f'"exact{n}" | "shared{n}" =>')


def prepare():
    """Read tracked Rust sources directly from the commit with the original results."""
    tree = ROOT / "source"
    tree.mkdir(parents=True, exist_ok=False)
    files = ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "src", "examples",
             "verification/w04/Cargo.toml", "verification/w04/Cargo.lock",
             "verification/w04/network", "verification/w04/src"]
    raw = subprocess.check_output(["git", "archive", "--format=tar", BASE, *files])
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        archive.extractall(tree, filter="data")
    driver = tree / "verification/w04"
    grant_controls(driver)
    return tree, driver


def build():
    if Path(os.environ["CARGO_TARGET_DIR"]).resolve() != (ROOT / "cargo").resolve():
        raise ValueError("use the dedicated diagnostic target")
    tree, driver = prepare()
    src = tree / "src"
    staged = src / "radial.rs"
    native = driver / "src/workers.rs"
    hashes = {}
    old = 8
    for variant, rows in VARIANTS.items():
        replace(staged, f"NonZeroUsize::new({old})", f"NonZeroUsize::new({rows})")
        replace(native, f".par_chunks_mut({old})", f".par_chunks_mut({rows})")
        replace(native, f"k * {old} + offset", f"k * {rows} + offset")
        old = rows
        if variant == "timed":
            instrument(src, driver)
        bins = ["network"] if variant == "timed" else ["network", "w04"]
        subprocess.run(["cargo", "build", "--offline", "--locked", "--release",
                        "--manifest-path", driver / "Cargo.toml",
                        *(word for binary in bins for word in ("--bin", binary))], check=True)
        out = ROOT / variant
        out.mkdir()
        for binary in bins:
            shutil.copy2(ROOT / "cargo/release" / binary, out / binary)
            hashes[f"{variant}/{binary}"] = digest(out / binary)
    (ROOT / "binaries.json").write_text(json.dumps(hashes, indent=2)+"\n")


if __name__ == "__main__":
    build()
