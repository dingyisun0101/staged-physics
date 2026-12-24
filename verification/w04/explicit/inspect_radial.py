"""Post-run check of code generation in the frozen x86-64 radial binaries."""
import csv
import json
import re
import subprocess
import sys

from build_explicit import BUILDS, ENGINES, HERE, ROOT, digest


def inspect(binary):
    """Locate scalar square roots in the specific Rayon fold and count separate callbacks."""
    output = subprocess.check_output(["objdump", "-C", "-d", binary], text=True)
    grouped = callbacks = total = 0
    fold = False
    for line in output.splitlines():
        if re.match(r"^[0-9a-f]+ <", line):
            fold = "ChunkProducer<" in line and "RadialInteraction<" in line and "apply_host" in line
            if re.search(r" <<staged_physics::radial::RadialInteraction<.*>>::apply_host::\{closure#0\}>:$", line):
                callbacks += 1
        elif re.search(r"\b(v?sqrtsd)\b", line):
            total += 1
            if fold:
                grouped += 1
    if total == 0:
        raise ValueError("unrecognized disassembly")
    return total, grouped, callbacks


if __name__ == "__main__":
    hashes = json.loads((HERE / "binaries.json").read_bytes())
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["engine", "variant", "scalar_sqrt_sites", "in_radial_chunk_producer",
                  "standalone_radial_callback_symbols"])
    for engine in ENGINES:
        for variant in BUILDS:
            key = f"{engine}/{variant}/w04"
            if digest(ROOT / key) != hashes[key]:
                raise ValueError(f"changed binary {key}")
            out.writerow([engine, variant, *inspect(ROOT / key)])
