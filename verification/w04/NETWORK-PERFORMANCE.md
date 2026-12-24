# W04 · Performance with persistent springs

**Completed.** All 12 [paired comparisons](../../docs/W04-NETWORK-RESULTS.md) passed the recurring time limit. This separate campaign measured the [mixed spring network](../../docs/PARTICLES.md#mixed-execution) after its [correctness checks](README.md#mixed-spring-networks). The previous [radial results](../../docs/W04-RESULTS.md) have no connection solver.

## Question

Can the staged CPU and mixed paths each stay within 10% recurring overhead of the matching native implementations? Can automatic selection do so against every listed reference when exact selection, motion, transfers and synchronization all count? The result applies only to the stated strategies, loads and observation cadence.

## Fixed model

Use dimensionless binary64, Cartesian distance v1, unwrapped coordinates in a periodic square of side 16, nearest images, unit masses, time zero and classical RK4 with step $1/32$. Use a zero-rest-length radial spring of stiffness $1/1024$ at distances at most 4 and a separate live spring of stiffness $1/128$. Use the [published stage and boundary order](../../docs/PARTICLES.md#persistent-spring-networks).

For logical particle $i=4g+j$, let $s=(g\bmod32)/2$ and set

$$x_i=((3g\bmod16)+js,(7g\bmod16)),\qquad v_i=(4j-6,0).$$

All integer inputs are exactly representable. Use explicit checked integer conversions. Each quartet has three possible links in rank order $(1,2),(0,1),(2,3)$ in local indices. Order quartets by increasing $g$. All particles have one incident site. Start with no links and an issue counter of zero. Resolve maximum cardinality among absent slots at distance at most $1/2$ after retiring active slots strictly beyond $3/4$. There is no immediate replacement of a retiring slot. The second endpoint receives momentum $(-1/64,0)$ at formation and $(1/64,0)$ at breakage. The first receives the opposite.

The relative speeds and different starting separations bring candidate slots through the periodic seam at different times. The first-ranked central slot can block two others under a greedy rule. Before timing, check that both sizes exhibit competing proposals, formation, survival and retirement. Preserve the observed counts. Stop for investigation if any expected behavior is absent.

| Particles | Steps | Slots | Synchronized observation interval |
| ---: | ---: | ---: | ---: |
| 64 | 512 | 48 | 16 |
| 512 | 128 | 384 | 16 |

## Fixed comparisons

Use a single release build with contraction disabled on both processors. Keep identical logical force order, finite checks, mass checks, ID order, impulse arithmetic and the 256-lane kinetic reduction. All inputs start on the host. Native implementations may reuse the same numerical routines and CUDA kernels. They must bypass program preparation and staged dispatch.

1. Native CPU with direct radial search.
2. Native CPU with indexed radial search.
3. Native mixed execution with resident CUDA motion and exact CPU selection.
4. Staged required CPU.
5. Staged required mixed.
6. Staged automatic with a grant for both processors and no preferences.

Check the selected provider and the declared exchange bound. No pure GPU strategy currently implements this complete law. Replacing the objective or omitting a boundary would invalidate the comparison. Compare the initial kinetic energy and ID field, both after every 16 steps, the complete final positions and velocities, time and step count bit for bit. Require a complete matching preflight at both sizes before warm-up. Reject any later mismatch.

## Schedule and limits

Use one fresh process at a time on logical CPU 2 and CUDA device zero on the RTX 4090. Apply the verified nine-CPU-equivalent and 8 GiB host-memory ceilings. Stop within 30 minutes of campaign execution, including diagnostics. Preserve all partial files. Reserve at most 270 seconds for at most three unscored diagnostic invocations per implementation and size, including any transfer calibration, and at most 1,530 seconds for qualification.

Record hardware, software, pins, flags, executable identities, parameters, actual providers, traffic and resource records. Fit placement estimates only on excluded diagnostics. Charge CPU selection in mixed compute costs, and price both byte directions and synchronization once. Freeze the projections, executable and strategy list before warm-up. Keep the estimates fixed across scored runs.

Use one excluded warm-up per path and size, then 19 paired rounds. Start with 64 particles in odd rounds and 512 in even rounds. Initialize Python's `random.Random(10405)` once. For each size in each scored round shuffle a fresh copy of the six entries in the order above. Preserve order, payloads, provider names and all four integer wall times. Setup includes initial observations, compilation and upload. Recurring time includes every step, search, selection, status check, transfer and scheduled observation. Completion covers final readback and teardown. Total spans all three intervals before serialization.

Apply the [paired method](RADIAL-PERFORMANCE.md#timing-and-analysis) independently to each size. Compare required CPU with both CPU references, required mixed with native mixed, and automatic with all three references. For each comparison use the median and the 14th smallest of 19 paired recurring ratios. Require every upper bound to be at most $11/10$ by exact arithmetic. Keep failures and inconclusive results. Do not pool sizes, extend the run or discard outliers. Report drift, timer resolution and dependence limits separately.

## Preflight and frozen inputs

The [runner](network/main.rs) uses [standalone CPU motion](network/cpu.rs), a [native CUDA driver](network/mixed.rs) and the [public staged transition](network/staged.rs). All three native strategies call the [same native selector](network/boundary.rs). The native mixed driver bypasses prepared execution and directly launches the same numerical kernels on its own stream. With one incident site there is at most one persistent partner per particle. Both mixed implementations use the same packed adjacency length.

All three excluded [diagnostics](network/diagnostics.json) used the same release executable while the harness was under development. Their source revision identifies the library baseline. The [scope records](network/diagnostic-limits.json) omit local paths. For routing checks only, diagnostic automatic used a synthetic mixed preference in the cost estimates. All six implementations matched the entire payload at both sizes in each diagnostic. All three native paths also agreed on every event count. A contested quartet has all three proposals at the same boundary. One surviving link for one boundary contributes one survival count.

| Particles | Contested quartet-steps | Formations | Retirements | Surviving link-steps | Changed steps | Nonzero impulse steps |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 9 | 106 | 104 | 923 | 161 | 161 |
| 512 | 68 | 244 | 232 | 2,124 | 83 | 83 |

The [collector](network.py) uses the median required CPU and mixed recurring times across the three diagnostics at each size. After each native mixed diagnostic, measure 41 vector downloads, uploads and idle waits on an isolated stream. Each vector holds two binary64 components per particle. Subtract median idle wait time from each median copy-and-wait time, then divide by vector bytes. For each rate and wait cost take the median of three diagnostics at each size, average the two sizes and round once. These estimates price transfers at this workload's scale. They are not measurements of peak bandwidth.

Remove one estimate of the mixed boundary traffic from each mixed median before fitting the same nonnegative cost model as the [radial comparison](RADIAL-PERFORMANCE.md#frozen-implementation). The fitted base includes selection and scheduled observations. The planner adds the upper bound on transfer and synchronization cost once per step. The [frozen design](network/freeze.json) records rates in CPU and mixed ps per slot, CPU and mixed fixed ns per step, download and upload ps per byte and ns per wait, in that order. Traffic triples give download bytes, upload bytes and explicit waits. The predicted choices are CPU at 64 and mixed at 512. No scored observation enters the fit.

One payload per size is archived as hexadecimal, with each invocation checked byte for byte and identified by its digest. The little-endian fields are a u64 completed count, binary64 time, then the initial and scheduled observations. Each observation contains one binary64 kinetic energy and one u64 per slot plus the issue counter. Two binary64 tables follow in particle-major order, positions then velocities. Paths labeled `hybrid` and `mixed` denote native mixed and staged required mixed respectively. Round zero contains only warm-ups.

## Reproduction

To replay the archived receipts offline, use Python 3.11 or newer from the physics root. The [audit](audit_network.py) reproduces the design and the summaries, checks the effective limits, counts ratios on each side of the cutoff and recomputes the final kinetic energies from the archived velocity bits. It also checks the executable, four receipts and 276 local payload files if passed `--raw target/w04-network` on the measurement host.

```sh
python3 tools/limited_run.py --record target/network-replay.json -- python3 -B verification/w04/audit_network.py
python3 tools/limited_run.py --record target/network-tests.json -- python3 -B verification/w04/test_network.py
```

A fresh campaign needs a clean checkout, a Linux user systemd session, logical CPU 2 and CUDA device zero. The [frozen revision](https://github.com/dingyisun0101/staged-physics/tree/e6d89145b6f65378d44e5102695f430437410c3e) contains all six paths. Provide NVRTC 12.4 and the driver on the loader path and cache the locked dependencies first. Keep all four result directories and the new design together in a fresh output location.

```sh
export RUSTFLAGS="-Ctarget-cpu=native -Cllvm-args=-fp-contract=off"
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1
export CARGO_TARGET_DIR="$PWD/target/w04-network"
export CUDA_VISIBLE_DEVICES=0
python3 tools/limited_run.py --record target/network-build.json -- cargo build --release --offline --locked --manifest-path verification/w04/Cargo.toml --bin network
for i in 1 2 3
do
    python3 tools/limited_run.py --record "target/network-d$i.json" -- python3 -B verification/w04/network.py diagnostic "target/w04-network/d$i" || exit 1
done
python3 -B - <<'PY'
import json
from pathlib import Path
root = Path("target/w04-network")
with (root / "diagnostics.json").open("x") as file:
    json.dump([json.loads((root / f"d{i}/receipt.json").read_text()) for i in (1, 2, 3)], file)
PY
python3 tools/limited_run.py --record target/network-fit.json -- python3 -B verification/w04/network.py freeze target/w04-network/design.json --diagnostic target/w04-network/diagnostics.json
```

Inspect the complete diagnostics and record the fitted design before warm-up. The collector validates all six diagnostic payloads per size, the event checks, frozen binary and lockfile before collecting any paired rounds. Use the locally fitted file if the rebuilt binary differs. A new campaign stands on its own.

```sh
python3 tools/limited_run.py --record target/network-qualification.json -- python3 -B verification/w04/network.py qualification target/w04-network/qualification --diagnostic target/w04-network/diagnostics.json --design target/w04-network/design.json
```

The collector writes every raw payload and updates `receipt.json` after each invocation. The directory must be new. Preserve partial files if execution fails.
