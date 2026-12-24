# Reproducing W03

The [protocol](PROTOCOL.md) fixes all cases and decision limits. The [report](../../docs/W03-RESULTS.md) and [CSV](../../docs/verification/w03-moments.csv) give the measurements. The Python analysis is independent of the production integrator. Run the commands from the physics root.

## Recheck the archive

Use Python 3 with NumPy. The recorded environment used Python 3.13.2 and NumPy 2.5.3. These checks need no GPU. The first verifies the stored receipt and limits, the analytic controls and every CSV value. The second exercises the reducers and negative controls. Use the last command to display a fresh CSV.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B tools/check_w03.py
python3 -B verification/w03/test_moments.py
python3 -B verification/w03/moments.py --csv
```

The table uses x for normalized displacement and y for normalized velocity. Suffixes 2 and 4 indicate raw powers, xy is their cross product, lag denotes a one-time-unit lag product and drift is the late minus early second moment. For finite controls the band suffix is the completed step. The JSON stores 16 independent estimates per metric. Replot with optional Matplotlib using `python3 -B verification/w03/plot.py target/w03-velocity.png`.

## Generate fresh evidence

Use a clean source checkout at the [measured revision](https://github.com/dingyisun0101/staged-physics/tree/796e8106c13f82f0e7849e8d34836d7a2ece4d71), a Linux user systemd session, taskset with logical CPU 2 available, a CUDA device at index zero, nvidia-smi and compatible NVRTC and builtins on the library path. The CUDA-enabled executable supports both providers. Keep one bounded job active at a time. Use a fresh output directory with an existing parent. Hardware, compiler and math libraries can change the floating-point output.

```sh
set -e
export RUSTFLAGS=-Ctarget-cpu=native CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
fixture=verification/w03
out=target/w03-new
mkdir -p "$out"
python3 tools/limited_run.py --record "$out/build.json" -- cargo build \
  --manifest-path "$fixture/Cargo.toml" --target-dir "$out/build" --release --locked --features cuda
bin="$out/build/release/w03"
python3 tools/limited_run.py --record "$out/host.json" -- taskset -c 2 "$bin" host "$out/host.fields"
python3 tools/limited_run.py --record "$out/cuda.json" -- taskset -c 2 "$bin" cuda "$out/cuda.fields"
python3 tools/limited_run.py --record "$out/analysis.json" -- taskset -c 2 \
  python3 -B "$fixture/moments.py" "$out/results.json" --collect "$out/host.fields" "$out/cuda.fields" "$bin"
python3 -B "$fixture/moments.py" "$out/results.json" --csv
```

The [Rust fixture](src/main.rs) writes a new file starting with an ASCII line containing W03-v1, mode and size. Each case starts with a line containing its name and actual provider. Each observation stores replicate number, resolved seed, step, next bath event and next jump event as five little-endian u64 values, followed by 256 binary64 velocities and, for chains, 256 displacements in little-endian order. Inactive clocks are zero. Records are ordered by replicate then increasing time within the fixed case order.

The [reducer](moments.py) checks all coordinates, payload lengths and finite values. It projects chain fields onto the open-chain modes and retains the 16 independent summaries per statistic. The [reference](reference.py) constructs theoretical moments and checks an independently assembled stiffness matrix, stationary residuals, transient bounds, lag products and finite RK4 traces. The archived summaries support recalculation of the statistical decisions. The local field files are about 49 MiB per provider and are excluded from Git. Regenerate them to repeat the projections from the original fields.
