# staged-physics

Enable `state` for [width-generic mechanical quantities](docs/CONTRACT.md#mechanical-quantities).
Use `Motion` for a single body and `PeriodicCell` for particle matrices.
Use `SpringMass` for a checked acceleration and `BathStep::velocities` for
a named velocity ensemble.

Use `LinearSpring` for checked coefficients and `spring_force` for symbolic
displacements. Combine laws in the application's own
[`stencil!`](https://github.com/dingyisun0101/staged-math/blob/v0.8.0/examples/transport.rs)
rule. The application selects boundary conditions and integrator order.
See the [coupled chain](https://github.com/dingyisun0101/numerical-methods-for-physics/tree/main/cases/advanced/02-coupled-chain)
for a complete periodic investigation.

Resolve the executor's manifest once. The Langevin bath, single and batched
kick and drift, spring forces, and shifted radial sums accept either precision.
`BathStep::apply_indexed` preserves global draw coordinates across partitions.
`radial_sum` computes opposite forces, potential and virial from one law.
The specialized open-chain RK4, BAOAB and particle field implementations
require binary64. `Model::resolve` rejects an incompatible manifest before
allocating those roles. Generic operations use staged-math 0.8.0.

Declare physical state, choose the law and integrator, then prepare once. In an open spring chain, displacement and velocity share a site axis. Each run binds its own initial values and coupling strength.

```toml
[dependencies]
staged-physics = "0.6.0"
```

Upgrading from 0.1.0 requires changes to the API and feature selection. See the [release notes](CHANGELOG.md).

For [ordered categorical sweeps or synchronous threshold graphs](docs/DISCRETE.md), enable `discrete`. The [example](examples/discrete.rs) runs both on the host. The native [kick and drift maps](src/splitting.rs) accept signed step durations without requiring any features.

Enable `particles` to [declare and evolve particle fields](docs/PARTICLES.md#deferred-particle-fields) independently of the chain. The [two-particle example](examples/particles.rs) shares axes across declarations, observes kinetic energy and resumes a checkpoint.

The default build provides [Hooke's law](src/spring.rs), [unordered and directed connections with selectable images](docs/CONNECTIONS.md), [shared connection limits](docs/CONNECTIONS.md#shared-capacity), [formation selection](docs/CONNECTIONS.md#selecting-new-connections), [deterministic and stochastic connection changes](docs/CONNECTIONS.md#formation-and-breakage-at-a-boundary), [momentum jumps and the isolated Langevin bath](docs/STOCHASTIC.md) without an execution context. Enable `chain` for typed state, live and initial energy, and fixed-step RK4 or Langevin integration. An [optional endpoint impulse](docs/CONNECTIONS.md#impulses-on-accepted-connection-changes) can change velocity when a link forms or breaks. For paired experiments, [separate correspondence keys](docs/CONNECTIONS.md#pairing-lifetimes-across-cases) keep random breakage trials aligned when ID histories diverge. The [complete example](examples/spring_chain.rs) uses only the physics crate directly. Its lower libraries are pinned in the [manifest](Cargo.toml) and [lockfile](Cargo.lock).

```rust
let chain = model.spring_chain(1.0, 1.0)?;
let energy = chain.energy(&q, &v)?;
let initial = energy.at_initialization();
let evolution = chain
    .dynamics(&mut q, &mut v)?
    .integrate(RungeKutta4, 1.0 / 64.0)?;
let program = manifest.program()
    .transition(evolution)
    .retain(&initial)
    .retain(&energy);
```

For [Langevin dynamics](docs/STOCHASTIC.md#full-langevin-integration-with-baoab), choose the bath and then the integration method. Each successful step publishes both fields and the next event together. The [runnable example](examples/langevin.rs) also applies a separate signed impulse after each step and supports checkpoint restart on either device.

```rust
let evolution = chain.dynamics(&mut q, &mut v)?
    .langevin(0.5, 2.0)?
    .integrate(Baoab, 1.0 / 64.0, &mut heat)?;
let kick = chain.impulses(&mut v, &mut jumps, 1.0 / 32.0, |word| {
    word.bit::<63>().select(1.0, -1.0)
})?;
let program = manifest.program().transition(evolution).transition(kick);
```

Run the three-site example and the [public API checks](tests/chain.rs) from the repository root on Linux with a user systemd session.

```sh
python3 tools/limited_run.py --record target/particles.json -- cargo run --locked --release --features particles --example particles
python3 tools/limited_run.py --record target/demo.json -- cargo run --locked --release --features chain --example spring_chain
python3 tools/limited_run.py --record target/langevin.json -- cargo run --locked --features chain --example langevin
python3 tools/limited_run.py --record target/tests.json -- cargo test --locked --all-features
python3 tools/check_docs.py
```

See the [model contract and full comparison commands](docs/CONTRACT.md). The `parallel` feature enables a compute-owned CPU pool. The `cuda` feature supplies resident RK4, [BAOAB and isolated bath execution](docs/STOCHASTIC.md#resident-cuda-execution). The [same typed impulse law](docs/STOCHASTIC.md#typed-impulse-laws) can run on either device. Use `host_impulses` for arbitrary Rust callbacks. CPU execution is the default. A GPU request needs an explicit grant and a compatible provider. The [W01 results](docs/W01-RESULTS.md) cover both workloads on the tested i9-13900KF and RTX 4090. See the [qualification protocol](verification/w01/QUALIFICATION.md) for the matched native comparisons, including a mixed CPU and GPU reference.

[W02](docs/W02-RESULTS.md) covers standalone typed impulses, the isolated bath, RK4 and BAOAB with and without a following impulse. All 64 recurring-time bounds met the 1.10 limit on the recorded system. The [reproduction guide](verification/w02/README.md) includes the offline receipt checks.

[W03](docs/W03-RESULTS.md) checks long-time fluctuations of the harmonic chain, the step-size dependence of kinetic energy and the energy added by independent impulses. The [reproduction guide](verification/w03/README.md) includes CPU-only verification of the archived statistics.

The [W04 checks](verification/w04/README.md) cover [open and periodic geometry](tests/particle_geometry.rs), [connection identity and replay](tests/connection_identity.rs) and [step-boundary updates](tests/connection_boundary.rs). A brief encounter can contribute a geometric force during integration while leaving persistent connections unchanged. The [native particle model](docs/PARTICLES.md) borrows positions, velocities and masses. Use one law to measure forces and advance motion. The [coupled host check](verification/w04/README.md#coupled-particle-motion) adds connection selection and impulses. The [per-run storage example](docs/PARTICLES.md#per-run-storage) declares the host workspace once. Use [typed radial dynamics](docs/PARTICLES.md#radial-interactions) to run one geometric law on the CPU or a resident CUDA provider. The [radial comparison](docs/W04-RESULTS.md) passed all 12 recurring timing checks. Automatic chose indexed CPU at 64 particles and resident CUDA at 512.

For [persistent spring networks](docs/PARTICLES.md#persistent-spring-networks), the same declaration can run on the host or keep motion on CUDA and select connections on the CPU. The [network comparison](docs/W04-NETWORK-RESULTS.md) passed all 12 recurring checks with exact CPU selection. Automatic chose indexed CPU at 64 particles and mixed execution at 512. Arbitrary particle callbacks remain on the host.

Both particle providers now capture CUDA graphs at instantiation. The [allocation checks](verification/w04/README.md#cuda-launch-and-observation-storage) cover motion, membership changes and scalar energy reads. The timing results above apply to the earlier revisions. In the [matched graph comparison](docs/W04-GRAPH-RESULTS.md), all 24 comparisons passed. The highest upper bound on median recurring overhead was 1.38%.

With those estimates held fixed at [seven new particle counts](docs/W04-HOLDOUT-RESULTS.md), Automatic met the 10% limit in 10 of 14 cases. It chose CUDA too early for radial motion at 68, 84 and 88 particles and mixed execution too early for persistent springs at 88. Indexed CPU was faster in all four cases.

For typed radial and spring network motion, a [worker ceiling](docs/PARTICLES.md#serial-and-parallel-cpu-placement) lets preparation rank serial execution and each profiled worker count before comparing eligible accelerator paths. Both CPU paths preserve per-particle addition order. In the earlier study with a [four-worker grant](docs/W04-PARALLEL-RESULTS.md), `Required(Cpu)` and `Automatic` selected the fastest native strategy in all ten validation cases. All 80 comparisons met the recurring time limit.

The [worker ceiling measurements](docs/W04-WORKER-CEILING-RESULTS.md) added independent two- and three-worker native references. All 140 comparisons at the five tested sizes from 60 to 512 particles passed. Eight of 28 comparisons at 16 particles exceeded the 10% upper bound, leaving the full panel unqualified. At 512 particles Automatic selected four workers for radial motion and mixed execution for the network.

A [16-particle CPU diagnostic](docs/W04-SMALL-RESULTS.md) found that four-row regions reduced recurring time by 20% for radial motion and 24% for the network with four workers selected. The narrower network plans retained substantial overhead. The [current CPU kernel](docs/PARTICLES.md#serial-and-parallel-cpu-placement) sizes regions using the particle count and selected concurrency.

In the [adaptive partition check](docs/W04-ADAPTIVE-RESULTS.md), four workers cut recurring time at 16 particles by 19% for radial motion and 23% for the network. Across the full CPU panel, 41 of 66 combinations were within the 10% bound against both native controls. The narrower network plans need further work.

A [CPU scheduling diagnostic](docs/W04-DISPATCH-RESULTS.md) found less overlap between force callbacks on narrower shared plans. Even with equally sized callbacks at 60 network particles, two- and three-worker selections in a four-thread pool took about 36% longer than matching staged pools.

The [explicit dispatch comparison](docs/W04-EXPLICIT-RESULTS.md) tested Rayon joins and assignment to specific pool threads. Each helped one network case but slowed radial motion. The existing shared dispatcher remains in use.

With [separate CPU profiles per pool capacity](docs/W04-ACTUAL-RESULTS.md), Automatic met the 10% limit against every eligible native path in 43 of 54 cases. The broader particle performance target remains open.

A [multi-point profile](docs/PARTICLES.md#device-cost-profiles) can replace the linear projection. After using the seven sizes for training, Automatic met the limit in [all 60 comparisons at ten fresh sizes per model](docs/W04-PROFILE-RESULTS.md). It chose the fastest native path in 19 of 20 cases. The largest upper bound on median recurring overhead was 3.71%.

Use [verified migration](docs/CONTRACT.md#migration-between-cpu-and-cuda) when changing providers at a checkpoint. The destination replays a separate reference trajectory before accepting the saved simulation.

The [previous library](legacy/README.md) is archived outside the active workspace. Neither it nor the independent solver is a runtime dependency.
