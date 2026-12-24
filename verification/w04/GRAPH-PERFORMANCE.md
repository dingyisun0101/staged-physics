# W04 · Particle performance with CUDA graphs

The [measured results](../../docs/W04-GRAPH-RESULTS.md) include separate setup costs, recurring comparisons and a replay guide.

## Question and controls

Can staged execution stay within the 10% recurring overhead limit when the [native driver](src/resident.rs) and [staged provider](../../src/cuda_particles.rs) both prebuild the same launch sequences? Use the existing [radial model and protocol](RADIAL-PERFORMANCE.md) and [persistent spring model and protocol](NETWORK-PERFORMANCE.md). Their published results describe earlier builds. Keep their receipts and frozen designs intact.

Both CUDA drivers capture one four-stage RK4 step, a kinetic reduction and, for a network, the checked velocity update. Each run has its own buffers, graphs and stream. The native driver launches its graphs directly without compute dispatch. The native mixed path continues to use the independent [host selector and packed adjacency](network/mixed.rs). Selection and all recurring transfers remain inside the timed loop. Both implementations skip a velocity launch for zero impulse. Neither uses a graph to skip an observation or an intermediate selection.

Use the original 64 and 512 particle inputs for 512 and 128 steps respectively. Charge setup through initial observation, including compilation, capture, upload and the first reduction. Time the entire stepping interval including synchronized observations every 16 steps. Record final readback and teardown separately. Check the full numerical payload against every other strategy and against the corresponding earlier archive before scoring.

## Fixed design

Run sequentially on logical CPU 2 and CUDA device 0 under the existing scope of nine CPU equivalents and 8 GiB RAM. Use one excluded radial diagnostic and three excluded network diagnostics, each limited to 90 seconds. Derive costs with the existing fitting rules and freeze the design before warm-up. Give each qualification at most 1,530 seconds. The combined campaign ceiling is 60 minutes. Stop on a failed preflight, provider mismatch, changed binary, inconsistent output or resource violation. Preserve partial records.

Each workload uses the original six strategies. Run one excluded warm-up per strategy and size, then 19 paired rounds in fresh processes. Keep the original shuffles and seeds 10404 and 10405. Compare required CPU with both native CPU paths, required CUDA or mixed with its native counterpart and Automatic with all three native strategies. Within each comparison use the 10th and 14th ordered recurring ratios for the median and one-sided upper bound. The bound must be at most 1.10 before rounding. Retain all outcomes and do not extend scoring. Two calibration sizes cannot establish placement quality at other sizes.

## Reproduction

Use a clean checkout of [the measured revision](https://github.com/dingyisun0101/staged-physics/tree/68b11064c61154b5a982721a31ff7356700cb5c5) with the pinned dependencies, NVIDIA driver and NVRTC 12.4 available. Set the environment for all commands below. Choose a fresh target directory for each repeat. Collectors refuse to overwrite existing run directories.

```sh
export CARGO_TARGET_DIR="$PWD/target/w04-graphs"
export RUSTFLAGS="-Ctarget-cpu=native -Cllvm-args=-fp-contract=off"
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 CUDA_VISIBLE_DEVICES=0
python3 tools/limited_run.py --record "$CARGO_TARGET_DIR/build.json" -- cargo build --locked --offline --release --manifest-path verification/w04/Cargo.toml --bins
```

Run the following from the physics root with the build environment above. Keep each condition in the same process environment. A failed command ends the sequence. Only invoke qualification after validating the numerical preflight.

```bash
set -e
w=verification/w04
root="$CARGO_TARGET_DIR"

collect_w04() {
    local family="$1" tag="$2" script="$3"
    shift 3
    python3 tools/limited_run.py --record "$root/$family-$tag.json" -- python3 -B "$w/$script.py" "$@"
}

collect_w04 radial d1 measure diagnostic "$root/radial/d1"
python3 -B "$w/freeze.py" "$root/radial/d1/receipt.json" "$root/radial/freeze.json"
python3 -B - "$root" <<'PY'
from pathlib import Path
import json, sys
folder = Path(sys.argv[1]) / "radial"
current = json.loads((folder / "d1/receipt.json").read_text())
old = json.loads(Path("docs/verification/w04-radial.json").read_text())
if current["payloads"] != old["payloads"]:
    raise ValueError("radial results changed")
PY
collect_w04 radial qualification measure qualification "$root/radial/qualification" \
    --diagnostic "$root/radial/d1/receipt.json" --freeze "$root/radial/freeze.json"

for tag in d1 d2 d3
do
    collect_w04 network "$tag" network diagnostic "$root/network/$tag"
done
python3 -B - "$root" <<'PY'
from pathlib import Path
import json, sys
folder = Path(sys.argv[1]) / "network"
cases = [json.loads((folder / f"d{i}/receipt.json").read_text()) for i in (1, 2, 3)]
old = json.loads(Path("docs/verification/w04-network.json").read_text())
if any(case["payloads"] != old["payloads"] for case in cases):
    raise ValueError("network results changed")
with (folder / "diagnostics.json").open("x") as out:
    print(json.dumps(cases, indent=2), file=out)
PY
python3 -B "$w/network.py" freeze "$root/network/freeze.json" --diagnostic "$root/network/diagnostics.json"
collect_w04 network qualification network qualification "$root/network/qualification" \
    --diagnostic "$root/network/diagnostics.json" --design "$root/network/freeze.json"
```

New measurements have their own executable hashes, timings and local payloads. Keep them separate from the published archive. Use the archived [offline replay](audit_graphs.py) to inspect the recorded campaign. Its optional `--raw` argument checks the original build directory against the published receipts.
