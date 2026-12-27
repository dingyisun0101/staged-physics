# Open spring chain

## Data and physical roles

Select `Model::resolve(manifest, Dimensionless)` for reduced values or `Model::resolve(manifest, Dimensional)` for typed parameters. In dimensional mode supply `Mass`, `Stiffness` and `TimeStep` in one consistent system of units. The caller chooses the scales. There is no automatic rescaling or implicit numeric conversion. Displacement and velocity are separate types in both modes. Bind finite binary64 field values in site order. Both declarations must use the same axis identity, even for equal lengths.

The [chain](../src/chain.rs) has a shared positive mass m and tether stiffness k, fixed at declaration. Each run supplies a nonnegative coupling c. All parameters and the positive step size must be finite. Reuse the prepared plan with c = 0 to run independent oscillators.

## Dynamics and observations

For each site i, q′ is v. Start the force at −k qᵢ. Add c (qⱼ − qᵢ) for each adjacent site j in left-to-right order, then divide by m to obtain v′. At an open end the missing neighbor takes the endpoint value at the current force evaluation, contributing zero force. The integrator evaluates both fields from one starting state. A failed step publishes neither output.

Choose `integrate(RungeKutta4, dt)` for the deterministic equations. For an underdamped heat bath, use `langevin(rate, energy)?.integrate(Baoab, dt, &mut events)` on the declared dynamics. The [BAOAB contract](STOCHASTIC.md#full-langevin-integration-with-baoab) specifies both force evaluations, the single full bath interval and the additional checkpoint fields. A separate impulse transition can follow either integrator.

The live energy sums ½ (m vᵢ² + k qᵢ² + c (qᵢ₊₁ − qᵢ)²) over sites. The last bond term is zero. This counts each connecting spring once. The math layer uses a fixed reduction tree with groups of 256. Retain `energy.at_initialization()` to preserve an independent scalar for each run. Observing energy never advances the state.

The [tests](../tests/chain.rs) use the [independent discrete solver](../verification/w01/src/reference.rs) at every step through step 64, including a 257-site case with a partial reduction block. They also check checkpoint replay and the three-site continuous solution at t = 1 through the same discrete reference at 16, 32 and 64 steps. The library and [example](../examples/spring_chain.rs) have no dependency on the solver.

## Portable restart

For a [portable checkpoint](https://github.com/dingyisun0101/staged-compute/blob/1ae2ead787db4bc28dc2aacd6d0c9ab509d57bcf/docs/CONTRACT.md#portable-checkpoints), register the fields and the original energy measurement on the prepared plan. The [chain](../src/chain.rs) registers its private coupling without making it available for arbitrary writes.

```rust
let mut schema = plan.checkpoint_schema("unit-chain-rk4-dt-1-64", 1)?;
schema.field("displacement", q.field())?;
schema.field("velocity", v.field())?;
chain.checkpoint_coupling(&mut schema, "coupling")?;
schema.initial("initial-energy", &initial)?;
let bytes = schema.export(&run.checkpoint()?)?;
```

Use the same logical names and model revision in a fresh preparation. Resume with `let mut resumed = schema.import(&bytes)?.into_run()?;`. The caller owns the revision and must distinguish changes to the dimensional convention, mass, tether stiffness, integration method, time step, site interpretation and numerical environment. The coupling value is a per-run binding carried in the archive. Live energy is evaluated on demand. V1 requires the same execution provider and device kind. The archive contains no CPU work buffers or device handles.

The [restart tests](../tests/chain.rs) rebuild the 257-site model after step 19 and run through step 84. Each provider is checked separately against uninterrupted execution and the independent solver, including the restored initial energy and coupling of 0.25.

## Migration between CPU and CUDA

Opt in to [v2 reference replay](https://github.com/dingyisun0101/staged-compute/blob/1ae2ead787db4bc28dc2aacd6d0c9ab509d57bcf/docs/CONTRACT.md#verified-migration-between-providers) before saving a checkpoint for another provider. Both plans use the same named data and numerical identity. Include the fixed coefficients, dimensions, integration convention, time increment, arithmetic policy and model revision. The coupling is a read-only binding, so a changed coupling needs fresh qualification. A host-to-CUDA example follows.

```rust
let contract = "dimensionless/m=k=1/rk4-dt=1-64/f64/no-contraction/v1";
let source = schema.bitwise_migration(contract, MigrationSampling::Deterministic)?;
let start = source.export(&fixture.checkpoint()?)?;
fixture.execute()?;
let one = source.export(&fixture.checkpoint()?)?;
fixture.execute_steps(64)?;
let end = source.export(&fixture.checkpoint()?)?;
let saved = source.export(&production.checkpoint()?)?;

let target = cuda_schema.bitwise_migration(contract, MigrationSampling::Deterministic)?;
let verified = target.qualify_from((Cpu, "host"), &start, &[(1, &one), (64, &end)])?;
let mut resumed = verified.import(&saved)?.into_run()?;
```

The [257-site chain test](../tests/chain.rs) exercises both directions independently. It records a fixture with reversed initial fields, then saves a separate production run at step 19. The original plan and device storage are dropped before the destination is prepared. The destination qualifies the initial boundary, one step and a further 64-step batch. It compares the resumed fields, original energy and live energy to the independent solver at steps 19, 20 and 84. The final results also match the uninterrupted source trajectory bitwise.

A [separate indexed test](../tests/support/indexed_migration.rs) exercises the [math sampling contract](https://github.com/dingyisun0101/staged-math/blob/3cb112a8d66dfeb47b70d08988c329ddb9564097/docs/RANDOM.md#verified-migration). It changes providers at step 19 and compares the complete 64-bit decision history and next draw coordinate for each of 1,027 items. Both directions match uninterrupted execution and direct indexed evaluation. The device reverses the site order. A host-only normal sampler is ineligible for inline generation on the GPU.

These results cover the named models and tested environment. Qualification is a setup cost. A new destination preparation must qualify again. Persistent storage remains the application's responsibility.

## Setup calibration

The [CPU and CUDA calibration test](../tests/chain.rs) offers two complete binary64 programs with a required device on each. In the absence of comparable estimates for those alternatives, [compute](https://github.com/dingyisun0101/staged-compute/blob/1ae2ead787db4bc28dc2aacd6d0c9ab509d57bcf/docs/CONTRACT.md#bounded-calibration-at-setup) runs private fixtures. Each uses 257 sites, coupling 1 and an energy observation every eight steps. The total budget covers one warmup and three measured batches on each provider. Repreparing the same alternatives in this context reuses both readings.

The selected plan then starts a separate run at coupling 0.25. Check the initial energy and the first eight steps against the discrete reference regardless of the selected provider. This exercises setup and replay isolation. It establishes no sustained timing bound. Ordinary single-program placement continues to use the configured device projection.

## Placement within a sweep

The [dimensional comparison](../tests/chain.rs) prepares two 513-site cases under [one common binary64 assignment](https://github.com/dingyisun0101/staged-compute/blob/1ae2ead787db4bc28dc2aacd6d0c9ab509d57bcf/docs/CONTRACT.md#one-choice-for-a-declared-sweep). Automatic placement chooses the host for one case. A GPU preference selects the resident CUDA provider for the other. This single permitted representation requires no calibration. The test compares displacement, velocity and energy bits at initialization and after 1, 64 and 128 steps. The spring chain supports binary64 only.

The sweep checks both a fixed initial state and an independently reconstructed pair of initial states. The baseline draws host f64 normals for displacement and velocity in site order, using a distinct purpose for each quantity. The variant restores the indexed record and visits sites and purposes in reverse order. Both start with identical field bits and retain matching observations at all four boundaries on the tested CPU and GPU. This checks randomized initial conditions for the existing deterministic model.

## Indexed replay across devices

The [indexed CUDA test](../tests/indexed_cuda.rs) uses math's [versioned stream assignments and samplers](https://github.com/dingyisun0101/staged-math/blob/3cb112a8d66dfeb47b70d08988c329ddb9564097/docs/RANDOM.md) with the same CUDA driver and NVRTC interface as the spring-chain provider. The W01 benchmark stays deterministic. The [stochastic transitions](STOCHASTIC.md) are separate, opt-in operations.

The direct comparison covers 1,027 global items for each of two direct seeds and three independent cases. Each item uses a logical component, step and draw. A second launch changes the block size from 128 to 256 and reverses the mapping from lanes to items. All output bits match across the launches, including both normal transforms. CPU and GPU agree exactly on raw words, both uniform widths, bounded selections including empty ranges, and 64 successive binary decisions per item.

Cross-device normal samples use the check `abs(gpu - cpu) <= 16 * EPSILON * max(1, abs(cpu))` in their own precision. It allows small arithmetic differences in logarithm, square root and cosine. These measurements cover this configuration and sample set only. This tolerance applies only to the comparison of distinct native implementations.

| Width | Different normal bits out of 5,135 | Largest absolute difference |
| --- | ---: | ---: |
| f32 | 1,125 | 3.5762787e-7 |
| f64 | 808 | 4.440892098500626e-16 |

The paired comparison requires exact final sample bits. It restores the experiment record for the second case and changes both launch shape and lane order. For each of 1,027 items, both cases agree on the indexed word, f32 and f64 uniforms, a bounded selection, both CUDA normal widths and a host f64 normal transferred to the GPU. The test also compares the portable results against host samplers and both CUDA normals against their declared device functions. The CUDA cases share one compilation on the same device with contraction and flushing to zero disabled and precise division enabled.

Requesting the other native transform for either paired normal fails during setup. Independent cases can use either implementation. These checks establish replay for this configuration. Statistical quality and sustained timing require separate qualification.

```sh
python3 tools/limited_run.py --record target/indexed.json -- cargo test --locked --release --all-features --test indexed_cuda -- --ignored --nocapture
```

## Full W01 comparisons

Run the checker from a committed checkout. It builds the example in release mode with native CPU instructions, pins it to logical CPU 2 and checks the compact and large cases from the [W01 protocol](../verification/w01/README.md). It compares every energy reading and the digest of the entire little-endian payload, including both final fields, to the [native record](verification/w01-native.json). The optional second command repeats the check with a fresh byte-for-byte comparison against the independent solver. Use new receipt names each time.

```sh
python3 tools/limited_run.py --record target/check.json -- python3 tools/check_w01.py target/result.json

python3 tools/limited_run.py --record target/oracle-build.json -- cargo build --locked --release --manifest-path verification/w01/Cargo.toml --target-dir target/w01/build
python3 tools/limited_run.py --record target/compare.json -- python3 tools/check_w01.py target/compared.json --oracle target/w01/build/release/w01-native
```

These checks cover deterministic binary64 arithmetic on a single CPU thread. They establish no timing bound or cross-device replay guarantee. A required GPU placement without a grant fails at preparation.

## Verified single-thread results

The [comparison record](verification/w01-staged.json) identifies the [tested source](https://github.com/dingyisun0101/staged-physics/tree/68ff2c850ef945971c8e433fee64906a4846e2ee), compiler, executables, input protocol and output digests. The staged example matched fresh reference bytes for every observation and both final fields.

| Sites | Steps | Energies including initial | Final field values | Maximum relative energy drift |
| ---: | ---: | ---: | ---: | ---: |
| 65,536 | 2,048 | 33 | 131,072 | 1.19 × 10⁻⁸ |
| 1,048,576 | 512 | 9 | 2,097,152 | 2.97 × 10⁻⁹ |

The record includes two additional runs after rebuilding with a fresh Cargo home. The rebuilt executable had a different file digest. Both runs reproduced both original numerical payload digests. For the three-site test, the maximum absolute errors at t = 1 with step 1/64 were 4.14 × 10⁻¹⁰ at c = 0 and 4.74 × 10⁻⁹ at c = 1.

Five external consumers each declared one direct Git dependency. The compute consumer ran its own operations. Native math and the standalone spring used no compute provider. The tensor consumer exercised paired updates and reductions. The physics chain used the complete example. Cargo metadata confirmed that all library sources came from the pinned Git checkouts. The record includes their dependency chains and resource limits.

## Regression after the math expansion

The [deterministic comparison](verification/w01-math.json) checks [physics](https://github.com/dingyisun0101/staged-physics/tree/108e2122dd238bdf5115a4cb0aa359fff796f6ed) with [math](https://github.com/dingyisun0101/staged-math/tree/cf741ee37b93a8be15388c78bdf3a3dd02553068) and [compute](https://github.com/dingyisun0101/staged-compute/tree/1e864efebc4c92749696da6abc8683cfaa494f1c). Both full single-thread workloads matched a fresh independent solver byte for byte. Four CPU workers, required CUDA and automatic selection each reproduced the same output digest for each workload. Automatic selected CUDA both times. Seven independent consumers resolved their libraries from Git. Native math used no compute dependency.

To repeat the provider checks, use the single-thread reference procedure above. Build the example with all features, native CPU instructions and one release code generation unit. Run each supported mode on the qualification host with the CUDA runtime available. Use a fresh output directory for every run.

```sh
RUSTFLAGS=-Ctarget-cpu=native CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 cargo build --locked --release --all-features --example spring_chain
for case in compact large; do
    for mode in cpu4 cuda automatic; do
        taskset -c 0,2,4,6 target/release/examples/spring_chain sample "$mode" "$case" "$case-$mode.bin"
        sha256sum "$case-$mode.bin"
    done
done
```

Check the printed provider and the digest against the comparison record. The [paired timing results](W01-RESULTS.md) apply to their recorded revisions. This regression covers numerical correctness only.

## Placement and completion

Use `ExecutionContext::declare().cpu_workers(count)?` with the `parallel` feature to grant a pool of nonzero size. With the `cuda` feature, `grant_gpu(projection)` enables the [resident implementation](../src/cuda.rs) for RK4 or BAOAB with an optional [typed post-step impulse](STOCHASTIC.md#typed-impulse-laws) and retained energy measurements. The [local provider](../src/cuda_local.rs) also supports isolated impulses, baths and a bath followed by an impulse. The grant must supply estimates for the granted resources. The [example](../examples/spring_chain.rs) uses the prior native W01 rates for sustained work. Select a required, preferred or automatic device independently of this grant. An unrelated retained operation prevents resident fusion. Observe fields and retained results by their original handles. A late device measurement must be included before preparation.

For a deterministic chain of n sites with an initial energy, both paths retain two n-element host bindings, the coupling and the initial scalar. The host path needs two more n-element outputs. The CUDA path instead declares four n-element device arrays, two arrays of ⌈n/256⌉ partial sums and a four-byte error flag. The RK4 arrays and scalars are binary64. Each indexed purpose on a chain adds two u64 host bindings for its seed and next event, plus one u64 device counter. The local provider needs the two integer bindings per purpose, one velocity array on each side and a four-byte device flag. The [provider tests](../tests/chain.rs) check admission at this exact numerical budget and rejection one byte below it, including sizes across tile boundaries. This budget excludes driver, allocator and execution metadata.

For RK4 the CPU workers advance disjoint output tiles from overlapping immutable inputs. A failed multi-step tile is recomputed as single steps to locate the first failure. The GPU binds the [physical force and energy](../src/law.cu) to the math kernels with contraction disabled. Compilation belongs to plan preparation. Each RK4 or BAOAB run gets private buffers, one stream and a 64-step graph. The [thermal providers](STOCHASTIC.md#resident-cuda-execution) check event exhaustion before launching a batch. Odd entry states and residual steps use individual launches as needed. Each step can set a persistent error flag that is checked before returning from the batch. GPU failure invalidates the run and leaves its count at the last confirmed batch boundary. Use `run.checkpoint()?` before work that may need recovery, then `run.restore(&saved)?` to reconstruct the same plan's state.

The [paired timing protocol](../verification/w01/QUALIFICATION.md) defines the CPU, GPU and combined grants and their acceptance tests. The [correctness tests](../tests/chain.rs) include opt-in hardware tests. The GPU path uses binary64 on device 0 with a CUDA 12.4-compatible driver and NVRTC runtime. All implementations use the same coupling input, observation periods and step size.

## Periodic and ensemble updates

Specify a periodic lattice with `math::stencil!`, using the same rule for the
host and CUDA. Choose the grid, physical coefficients, boundaries and temporal
order in the application. `spring_force(k, displacement)` returns −k times
the displacement and supports symbolic components. Check stiffness at setup.
Use `splitting::kick_one` and `drift_one` for a single vector, or `kick`
and `drift` on aligned slices. Both paths reject nonfinite updates.

The specialized open-chain RK4 tiles and BAOAB steps live in this crate.
RK4 reconstructs the endpoint at every stage. BAOAB joins all positions
before the final kick. Both share `math::REDUCE_CUDA` with other providers.

For a prepared Langevin step, velocity i receives the standard normal from the supplied random step at (first + i, component). The caller supplies distinct logical coordinates for independent ensembles and retains control of the spatial integration rule. The batch writes a distinct next buffer.

For an unordered pair within the inclusive cutoff the radial law supplies potential U(r) and outward radial force F(r) in caller units. The second particle receives F(r) times displacement from first to second divided by r. The first receives the opposite. The potential and scalar virial sums count each pair once and add U(r) and r F(r). Coincident particles fail. Use the same cutoff and potential shift in both outputs of the law. Discard the force buffer after an error.

## Mechanical quantities

Use the state feature for the evaluated mathematical roles. The study resolves
component precision before creating any velocity vector or configuration.
The same implementation accepts either supported width. The older resident
chain and particle implementations still require double precision.

A Motion has position and velocity in a common Cartesian basis. Apply a kick
with an acceleration and a signed duration. A PeriodicCell holds distinct
particle and component axes. Its kick takes forces and a common mass, while
its drift preserves unwrapped coordinates. Only geometric pair searches use
nearest images. A positive OutwardForce is repulsive. Multiply ForcePerLength
by the positive separation exactly once. PairValue::force_shifted subtracts
the tangent of the potential at the cutoff, retaining a consistent derivative.

The stochastic velocity operation accepts draws on an item axis. For coupled
records use Binding::state and BathStep::propose inside a single transition.
Distinct initial conditions need independent draw coordinates unless the
scientific design explicitly pairs their noise.
