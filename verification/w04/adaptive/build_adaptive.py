"""Build matched W04 CPU controls from pinned Rust sources in an isolated directory."""
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = Path("target/w04-guard")
FIXED = "d838a17d2891effc3c56ffdd35b896a7b284f7c2"
ADAPTIVE = "4e2ef8ce4b92cf81f29b284fa41c7ef54101e1ec"
BINARIES = {"radial": "w04", "network": "network"}
VARIANTS = ("fixed", "adaptive")


def hashes(root=ROOT):
    return {f"{variant}/{name}": sha256((root / variant / name).read_bytes()).hexdigest()
            for variant in VARIANTS for name in BINARIES.values()}


def build():
    """Change only the force kernel and native worker implementation between builds."""
    if Path(os.environ["CARGO_TARGET_DIR"]).resolve() != (ROOT / "cargo").resolve():
        raise ValueError("use the dedicated build directory")
    source = ROOT / "source"
    source.mkdir(parents=True, exist_ok=False)
    paths = ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "src", "examples",
             "verification/w04/Cargo.toml", "verification/w04/Cargo.lock",
             "verification/w04/network", "verification/w04/src"]
    # Both controls use identical argument parsing, including the extra sizes.
    tree = subprocess.check_output(["git", "archive", "--format=tar", ADAPTIVE, *paths])
    with tarfile.open(fileobj=io.BytesIO(tree)) as archive:
        archive.extractall(source, filter="data")
    for variant, revision in zip(VARIANTS, (FIXED, ADAPTIVE), strict=True):
        for path in ("src/radial.rs", "verification/w04/src/workers.rs"):
            (source / path).write_bytes(subprocess.check_output(["git", "show", f"{revision}:{path}"]))
        subprocess.run(["cargo", "build", "--offline", "--locked", "--release", "--bins",
                        "--manifest-path", source / "verification/w04/Cargo.toml"], check=True)
        out = ROOT / variant
        out.mkdir()
        for name in BINARIES.values():
            shutil.copy2(ROOT / "cargo/release" / name, out / name)
    (ROOT / "binaries.json").write_text(json.dumps(hashes(), indent=2) + "\n")


if __name__ == "__main__":
    build()
