# W01 native reference protocol

This independent fixture measures the [open, tethered spring chain](https://github.com/dingyisun0101/staged-compute/blob/ba5683803ea6fa7b2377133c260c4814ce721ee3/docs/IMPLEMENTATION-PLAN.md#first-cross-library-workload). It has no staged dependencies. It supplies comparison data for the rewrite. The [paired qualification](QUALIFICATION.md) uses fresh native runs and adds a split-domain comparator.

## Scientific contract

Use dimensionless displacement q, velocity v, unit masses and unit restoring stiffness. Start the acceleration at −q. Add c × (q_left − q), then c × (q_right − q). Omit missing neighbors. Use c = 1 for timings and c = 0 for an independent-oscillator control. Evaluate both derivatives (v, acceleration) at the four classical RK4 stages with fixed h = 1/64. For a state y and stage derivatives k₁ through k₄, the final addition is (h/6) times (((k₁ + 2k₂) + 2k₃) + k₄). Use binary64 throughout, with no contraction or reassociation.

For the three-mass check start with q = (1, 0, 0) and zero velocity. The three modal amplitudes are (1, 1, 1)/3, (1, 0, −1)/2 and (1, −2, 1)/6. Their squared frequencies are 1, 1+c and 1+3c. Multiply each amplitude by cos(ωt) for displacement and −ω sin(ωt) for velocity. At t = 1, require successive maximum errors in the six components to decrease by factors between 14 and 18 under step halving from 1/16 to 1/64. The finest error must be below 1e−7. Check both couplings.

For the other cases use zero-based site i with q = ((17i mod 251) − 125)/128 and v = ((31i mod 127) − 63)/256. Preserve the same starting values for every repetition. The patterns exercise both signs, nonzero initial velocities and asymmetric ends. There are no random draws.

At each observation assign the spring to its left site. Sum 0.5 × ((v² + q²) + c × (q_right − q)²) with the last site's spring contribution zero. Reduce groups of 256 in index order, padding with zero. Add upper halves to lower halves at strides 128, 64, …, 1, then repeat on block totals. Retain initial energy. Return each scheduled energy to the host and obtain both final fields. Require finite outputs, relative energy drift below 1e−6 and bitwise agreement with the discrete reference for this fixed arithmetic. The convergence check separately tests integration error.

## Workloads and evidence

| Case | Sites | Steps | Observation period |
| --- | ---: | ---: | ---: |
| compact | 65,536 | 2,048 | 64 |
| large | 1,048,576 | 512 | 64 |

Use one CPU thread, a resident four-worker CPU pool and one CUDA device as separate grants. Pin the single thread and CUDA caller to logical CPU 2 and the four workers to the set 0, 2, 4, 6. Run one job at a time within the existing resource limits. Both native kernels fuse the RK4 stages by recomputing neighboring derivatives over a five-site window. Mirror the first two samples across the left half-site and the last two across the right half-site to implement missing neighbors. The reference instead evaluates all four stages over whole arrays and assembles equal and opposite bond forces.

Before timing, verify each implementation against the independent full-state reference. Check open ends and a partially filled reduction block. For each timed case, run a complete warm-up per candidate and then seven complete fresh-process repetitions per candidate. Rotate the candidate order by one each round. Stop after seven rounds. Abort on failure or disagreement. Keep every measurement. Report median recurring time and range as descriptive native baselines.

Setup includes host input generation, provider initialization, allocation, initial transfers, compilation, graph preparation and initial energy. Recurring wall time includes all steps, dispatch, reductions, synchronized scalar readbacks and validation of scheduled energies. Completion includes recovering final fields and dropping backend resources. Report their sum separately. Binary evidence export and independent comparisons follow the timers. Store the initial and scheduled energy trace followed by final q and v in little-endian binary64 order.

These historical samples cover individual grants. See the [separate results](../../docs/W01-RESULTS.md) for the combined CPU and GPU grant. The [V02 and V03 requirements](https://github.com/dingyisun0101/staged-compute/blob/ba5683803ea6fa7b2377133c260c4814ce721ee3/docs/IMPLEMENTATION-PLAN.md#verification-and-performance-baselines) govern paired comparisons.

## Measured native baselines

The [raw receipt](../../docs/verification/w01-native.json) records the [tested source](https://github.com/dingyisun0101/staged-physics/tree/26231f6d46fe476a4199a36c82d028496d4bf8b3/verification/w01), release binary and lockfile digests, toolchain, CPU affinities, device, driver, job limits, reference energy traces and individual samples. Times below are **milliseconds per full workload**, with seven repetitions for each row. Each median is computed independently. The median total uses each run's actual sum.

| Case | Provider | Setup | Recurring | Recurring range | Completion | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| compact | 1 CPU thread | 0.355 | 242.884 | 237.430–284.533 | 0.047 | 243.252 |
| compact | 4 CPU workers | 0.482 | 76.480 | 74.973–78.891 | 0.036 | 76.973 |
| compact | RTX 4090 | 148.628 | 26.254 | 26.186–28.554 | 44.717 | 224.900 |
| large | 1 CPU thread | 5.404 | 963.186 | 959.345–1134.095 | 0.523 | 969.143 |
| large | 4 CPU workers | 5.211 | 272.874 | 268.319–274.665 | 0.527 | 278.744 |
| large | RTX 4090 | 153.603 | 104.464 | 96.251–104.776 | 51.147 | 309.557 |

On this i9-13900KF and RTX 4090 the ratio of four-worker CPU to GPU recurring time was 2.91 for compact and 2.61 for large. The four-worker CPU had the lowest total median in both cases when each process created its own execution resources. For a reused plan, preserve that distinction when projecting placement. The totals include the in-process setup and completion described above. They exclude process launch, file output and comparison work. A fresh process can benefit from existing system and compiler caches.

All 42 measured executions and six warm-ups matched the independent discrete solver byte for byte across the scheduled energy trace and both final fields. The maximum relative energy drift was 1.19 × 10⁻⁸ for compact and 2.97 × 10⁻⁹ for large. At t = 1 and h = 1/64, the three-site maximum absolute error was 4.14 × 10⁻¹⁰ without coupling and 4.74 × 10⁻⁹ with coupling. Exact agreement here is specific to this deterministic arithmetic and configuration.

## Reproduce

Use the physics repository root and its pinned Rust toolchain. The test crate is its own Cargo workspace. The active physics library has no dependency on this fixture. Run on Linux with a user systemd session, Python 3, taskset and the CPU set specified above. For CUDA, use a working driver, nvidia-smi and the CUDA 12.4 NVRTC and builtins libraries on the dynamic linker path. The run used libnvrtc.so.12.4.127. The kernel targets the selected device's compute capability. CUDA initialization failure terminates the job.

The following commands assume the locked crates are in the Cargo cache. Use a fresh receipt path on each invocation. The collector rejects changes to its source directory. Keep the raw samples alongside the resource record created by the project helper.

```sh
export CARGO_TARGET_DIR="$PWD/target/w01/build"
export RUSTFLAGS=-Ctarget-cpu=native
manifest=verification/w01/Cargo.toml

python3 tools/limited_run.py --record target/w01/cpu-tests.json -- \
  cargo test --manifest-path "$manifest" --release --locked --offline

python3 tools/limited_run.py --record target/w01/build-cuda.json -- \
  cargo build --manifest-path "$manifest" --release --features cuda --locked --offline

python3 tools/limited_run.py --record target/w01/native-measure.json -- \
  python3 verification/w01/collect.py "$CARGO_TARGET_DIR/release/w01-native" target/w01/native.json
```

The archived receipt appends the verified resource limits and usage from the job record, omitting local paths. To exercise an individual comparator, the binary accepts `verify cpu1`, `verify cpu4` or `verify cuda`. For comparison with future implementations, `sample oracle compact NEW_FILE` and `sample oracle large NEW_FILE` export the reference arrays. Apply the same resource wrapper. The [reference](src/reference.rs), [CPU code](src/cpu.rs), [CUDA dispatch](src/gpu.rs), [kernels](src/spring.cu) and [collector](collect.py) remain independently inspectable.
