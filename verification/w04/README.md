# W04 · Particle interactions

For historical timing runs, use the exact measurement revision linked from the corresponding report. The current driver lockfile uses the released dependencies. Archived hashes and results refer to the original builds.

The [CUDA graph protocol](GRAPH-PERFORMANCE.md) and [matched results](../../docs/W04-GRAPH-RESULTS.md) cover radial and mixed motion after launch capture. The [offline audit](audit_graphs.py) verifies both archives and optionally checks the original binary files.

The [holdout protocol](HOLDOUT.md) tests Automatic at seven new sizes per model with those graph estimates unchanged. The [results](../../docs/W04-HOLDOUT-RESULTS.md) show four early switches away from indexed CPU. The [holdout audit](audit_holdout.py) also replays the original calibration.

The [profile protocol](PROFILES.md) reuses the seven sizes for training and tests ten independent sizes per model. The [results](../../docs/W04-PROFILE-RESULTS.md) include 60 paired comparisons. Run the [offline audit](audit_profiles.py) to reconstruct the training tables, verify projected costs and reproduce all comparisons.

The [parallel protocol](PARALLEL.md) adds the four-worker pool to both native and staged execution. The [results](../../docs/W04-PARALLEL-RESULTS.md) cover 80 comparisons across three policies. The [audit](audit_parallel.py) replays both archives offline and can also check raw files and exercise each placement on the measurement machine.

The [worker ceiling comparison](WORKER-CEILING.md) measures selection among two, three and four workers in one shared pool. The [results](../../docs/W04-WORKER-CEILING-RESULTS.md) show 160 of 168 passing comparisons. All eight misses occurred at 16 particles. The [audit](audit_ceiling.py) checks the original profiles, worker counts and all paired decisions.

The [small CPU diagnostic](small/README.md) varies the grant ceiling and region size at 16 particles. The [results](../../docs/W04-SMALL-RESULTS.md) separate force work from connection decisions. The [replay](small/audit_small.py) checks the recorded schedule, timings and numerical digests independently of the scored panel.

The [adaptive partition protocol](adaptive/README.md) covers 22 model and size cases, including uneven regions. The [results](../../docs/W04-ADAPTIVE-RESULTS.md) preserve both versions of the sizing rule. The [audit](adaptive/audit_adaptive.py) replays the corrected results by default.

The [dispatch diagnostic](dispatch/README.md) measures callback intervals, pool capacity and row grouping. The [results](../../docs/W04-DISPATCH-RESULTS.md) distinguish the exposed dispatch and join times from the time between the first and last callback. The [audit](dispatch/audit_dispatch.py) checks each interval record and regenerates four tables.

The [explicit dispatch experiment](explicit/README.md) changes only isolated compute snapshots. Its [results](../../docs/W04-EXPLICIT-RESULTS.md) cover recurring performance and callback overlap. The [audit](explicit/audit_explicit.py) reuses the same byte, environment and schedule checks.

The [CPU-only calibration](actual/README.md) freezes separate profiles by model and pool capacity before measuring Automatic. See the [results](../../docs/W04-ACTUAL-RESULTS.md) and [audit](actual/audit_actual.py) for the separate selection and native comparisons.

The geometry check moves three particles. The connection checks cover individual lifetimes and competition between pairs. Run them from the physics repository with the `chain` and `particles` features for their respective host declarations.

```sh
python3 tools/limited_run.py --record target/w04-host.json -- cargo test --release --locked --features chain,particles --test particle_geometry --test connection_identity --test connection_boundary --test connection_images --test pair_direction --test connection_capacity --test formation_selection --test connection_trials --test paired_connections --test connection_impulses --test impulse_boundary --test particle_forces --test particle_motion --test particle_storage --test particle_fields --test radial
python3 tools/limited_run.py --record target/w04-reference.json -- python3 verification/w04/trial_reference.py
python3 tools/limited_run.py --record target/w04-motion-reference.json -- python3 verification/w04/particle_reference.py
```

## Open and periodic geometry

The [geometric force check](../../tests/particle_geometry.rs) uses one position tensor with a particle axis of length three and a component axis of length two. Two live measurements read that tensor from the same prepared plan. Both visit all three pairs and apply a spring of stiffness 2 when the distance is at most 1.5. One uses open space, the other a [periodic box](https://github.com/dingyisun0101/staged-math/blob/c44e24472444927dcf11ab0b7f44624041d58af8/docs/CONTRACT.md#open-and-periodic-space) of lengths 10 and 8.

Particle 0 starts at $(0.5,0.5)$ and moves two units along the first axis each step. Particles 1 and 2 stay at $(9.5,7.5)$ and $(3.5,1.5)$. The table gives the expected partner and force on particle 0. The partner receives the opposite force.

| Step | Open space | Periodic box |
| --- | --- | --- |
| 0 | None | Particle 1, $(-2,-2)$ |
| 1 | Particle 2, $(2,2)$ | Particle 2, $(2,2)$ |
| 2 | Particle 2, $(-2,2)$ | Particle 2, $(-2,2)$ |
| 3 | None | None |

The periodic measurement initially finds a neighbor across both faces without changing the stored coordinates. At every boundary the native indexed search reuses one workspace across both geometries. Its pair set and all force components must match the independently declared direct loop. The index runs on observed positions in this check.

## CPU and CUDA cutoff comparison

**Result** · The [shared rule](https://github.com/dingyisun0101/staged-math/blob/1569f7ce3d0af0aac2dd67a02a847c8c76ec1c8f/docs/CONTRACT.md#cartesian-distance-v1) passed all 14,349 distance and 43,047 inclusive cutoff comparisons on the tested CPU and GPU. The [device test](../../tests/particle_cutoff_cuda.rs) compares every distance bit to an independent reference and checks host direct search, host indexed search and CUDA decisions. It repeats the device calculations with both 128 and 256 threads per block. The test requires exact equality. It evaluates displacement vectors supplied to the distance primitive. It does not exercise device image selection or advance a trajectory.

| Inputs | Distances | Cutoff decisions | Differences |
| --- | ---: | ---: | ---: |
| Two components, integers 1 through 64 | 4,096 | 12,288 | 0 |
| Three components, finite exponent fields and special cases | 10,253 | 30,759 | 0 |

For each point, check the radii immediately below, at and immediately above its independently rounded length. Clamp the radii to the finite nonnegative range. At overflow all three comparisons must exclude the pair and the public host distance must report overflow.

For the two-dimensional grid let $e=\lfloor\log_2(x^2+y^2)/2\rfloor$, $N=(x^2+y^2)2^{2(52-e)}$ and $q=\lfloor\sqrt{N}\rfloor$. The rounded significand is $q+1$ if $N-q^2>q$ and $q$ otherwise. The reference uses integer arithmetic. Its results also agree with square roots of the exact small integer sums. Squaring arbitrary floating-point coordinates this way could overflow or underflow.

The [three-component reference](distance_reference.py) represents each magnitude as a whole number of units of $2^{-1074}$. At each fold it uses Python integers for the sum of squares and integer square root. It compares four times the sum against the square of twice the midpoint, rounding exact ties to even. The cases cover all finite binary64 exponent fields, signed zero, subnormals, gaps near 26 and 27, exact halfway results, both neighboring inputs and overflow.

**Historical comparison** · The [earlier library comparison](https://github.com/dingyisun0101/staged-physics/blob/4af44a581225b49f86df98e9cee7f706051aa77a/verification/w04/README.md#cpu-and-cuda-cutoff-comparison) found 598, 601 and zero different decisions at those three radii on the two-dimensional grid. For $(1,5)$ and radius `5.0990195135927845`, the earlier CUDA implementation excluded the pair. Both providers now return `0x401465655f122ff6` and include it. The test inputs deliberately target the cutoff and do not estimate disagreement frequency in simulations.

These checks used Rust 1.100.1 in release mode, an i9-13900KF with glibc 2.43, an RTX 4090 and NVRTC 12.4 targeting `compute_89`. Contraction and flushing subnormals to zero were disabled. The reference needs Python 3 with `math.isqrt`.

```sh
python3 tools/limited_run.py --record target/w04-cutoff.json -- cargo test --release --locked --all-features --test particle_cutoff_cuda -- --include-ignored --nocapture --test-threads=1
```

## Resident radial motion

The [image comparison](../../tests/particle_geometry_cuda.rs) checks 8,149 two-dimensional displacements on an RTX 4090. Integer positions span periods from 1 through 13. Additional cases include reversed order, signed zeros, half-period ties, subnormal periods, residuals at a seam and opposite extremes in open and periodic space. Device overflow decisions agree with the host. All finite displacement components and resulting lengths agree bitwise.

The [radial checks](../../tests/radial.rs) exercise a [typed coefficient](../../docs/PARTICLES.md#radial-interactions) on the host and the `cuda-particle-rk4` provider. The first check uses a coefficient of $r-6$ and a displacement of $(3,4)$. At radius five the second endpoint receives $(-3,-4)$. One representable radius below five it receives zero.

Two particles starting at $(1,-1)$ in one dimension with velocities $(-1,1)$ and masses $(2,2)$ enter radius one at a middle stage. For $k=3$ and $h=1$ the endpoint is $(-1/2,1/2)$ with velocities $(-2,2)$ and kinetic energy eight. Both required providers reproduced the reference.

A second law uses $g(r)=r/32-1/4$, radius equal to the binary64 rounding of $\sqrt{26}$, step $1/32$ and initial time $1/2$. Run two particles in open space and 257 particles in a periodic box of sides 14 and 12. At each of four endpoints compare all position, velocity, mass and time bits and both live and retained initial kinetic energy. Import a CUDA checkpoint after two steps. Compare the resumed trajectory to the host, a single uninterrupted CUDA batch and an automatically placed batch. The 257-particle case requires a second reduction pass.

The GPU plans passed at the exact numerical grant and rejected one byte less. The routing check supplied synthetic projections of $2000n^2$ and $200n^2+10000$ picoseconds for CPU and GPU respectively. Automatic placement selected the host for two particles and CUDA for 257. These projections verify policy handling only.

An unresolved clock increment, an invalid mass and a non-finite radial coefficient rejected execution. Restoring a valid checkpoint recovered a failed GPU run. An additional host-only callback prevented required GPU placement. The spring-chain CUDA graph and BAOAB replay checks passed with the shared reduction helper.

```sh
python3 tools/limited_run.py --record target/w04-radial.json -- cargo test --release --locked --all-features --test particle_geometry_cuda --test radial -- --include-ignored --test-threads=1 --nocapture
```

**Migration** · Check each direction separately for both workloads. Use the same masses and geometry with reversed velocity signs and a zero start time as the qualification fixture. The destination must reproduce the fixture archive after one step and then three more. The direct import of the actual two-step save fails before qualification. The verified route then resumes it with matching completed count, clock, fields, live energy and initial energy. Two more steps match uninterrupted execution. The recorded numerical contract includes the distance version, radius bits, coefficient, integration rule, time step and arithmetic convention.

The host transition now builds an index for selective periodic cutoffs. The native test moves points across the periodic seam and compares all force bits with direct traversal after each move. The staged test accepts the exact host storage grant and rejects one byte less. The extra charge is precisely one index. Open space, two particles or a cutoff reaching half the first period omit it. The CUDA replay test still passes with its original device budget. A separate Rust project ran native indexed forces and a staged periodic step using the pushed physics revision. Its default dependency graph contained only physics and math. Enabling `particles` added compute. Both ran offline with the lockfile.

The [allocation test](../../tests/radial_allocations.rs) checks both search paths using a thread-local counter and a full field read as a positive control. The [paired comparison](../../docs/W04-RESULTS.md) followed the [fixed protocol](RADIAL-PERFORMANCE.md). Automatic selected CPU for 64 particles and CUDA for 512. Qualification covers one radial law. The [mixed network checks](#mixed-spring-networks) and [network timings](../../docs/W04-NETWORK-RESULTS.md) cover a separate workload. Fully resident selection and indexed GPU search remain open.

```sh
python3 tools/limited_run.py --record target/w04-allocation.json -- cargo test --locked --release --features particles --test radial_allocations
```

### CUDA launch and observation storage

The [caller allocation checks](../../tests/radial_allocations.rs) run the resident and mixed particle providers in separate processes. Each case uses 257 unit masses on an open line with zero spring stiffness, a zero radial cutoff and unit steps. Two particles start at $(-1,1)$ with velocities $(1,-1)$. The other 255 stay at 10. This size requires two kinetic reduction passes.

The mixed case has one slot between the moving particles, one site each and priority selection. At contact the second particle receives momentum $-1/2$ and the first receives $+1/2$. Kinetic energy rises from 1 to 2.25. Separation beyond $1/2$ on the next step retires the link and reverses those impulses. Energy returns to 1. After two more steps the first particle is at 3.5. Without connections it reaches 3. The second particle mirrors the first.

Run the first step and energy read before any checkpoint transfer. Then instantiate an independent run, save its initial state, step through formation and retirement and batch the last two steps. Repeat from the checkpoint. Verify the original run remains at the contact boundary. Each full position copy must trigger the allocation counter.

| Caller operation | [Previous revision](https://github.com/dingyisun0101/staged-physics/tree/a9c62406ccde50c5a6adbf2ab4a900b548a272b4) | With captured graphs and typed live reads |
| --- | ---: | ---: |
| First resident step in a fresh process | 14 | 2 |
| First mixed step in a fresh process | 16 | 2 |
| Resident step after first use | 12 | 0 |
| Mixed step with formation or retirement after first use | 14 | 0 |
| Two steps without a membership change after first use, either provider | 24 | 0 |
| One energy read, including first use | 5 | 0 |

Counts include Rust allocation and reallocation calls on the calling thread. The previous revision used the same inputs and assertions on results with the count assertion replaced by logging. The two first-use calls are consistent with lazy symbol resolution in the pinned driver bindings. The regression asserts zero on the independent run, including its first step and the first step after restore. Setup, checkpoint operations, owned field copies, driver storage, GPU allocations and other threads are outside those assertions. The [radial](../../docs/W04-RESULTS.md) and [network](../../docs/W04-NETWORK-RESULTS.md) timings cover their frozen revisions. See the separate [matched graph comparison](../../docs/W04-GRAPH-RESULTS.md) for wall times.

Use a fresh process for each provider to reproduce the first-use counts. The combined test suite can reuse driver symbols.

```sh
python3 tools/limited_run.py --record target/w04-resident-storage.json -- cargo test --locked --release --features particles,cuda --test radial_allocations -- --ignored --nocapture resident_motion_and_energy
python3 tools/limited_run.py --record target/w04-mixed-storage.json -- cargo test --locked --release --features particles,cuda --test radial_allocations -- --ignored --nocapture mixed_motion_impulses
```

## Independent directions

The [direction tests](../../tests/pair_direction.rs) assign opposite continuous images to the two orientations of one periodic pair. Both survive an endpoint crossing with their own IDs. An unordered connection on the same pair retains the canonical orientation.

The host transition uses a box of length 6. Particle 0 stays at zero and particle 1 starts at 2.5 and moves by −1 per step. Each source can form a link at distance at most 2 if its signed nearest displacement toward the target is at least −0.5. An existing link breaks only when that displacement falls below −0.5. The ID table uses zero for an empty row in this test.

| Step | 0 → 1 | 1 → 0 |
| --- | --- | --- |
| 1 | 1 | 0 |
| 2 and 3 | 1 | 2 |
| 4 and 5 | 0 | 2 |
| 6 | 0 | 0 |
| 7 | 3 | 0 |
| 8 | 3 | 4 |

At step 5 the surviving direction is outside the formation radius. Import that archive into a newly declared model. Check both IDs and complete archive bytes against continuous execution, then compare the final archive with one eight-step batch. The two source rows encode the fixed endpoints and orientation. A general changing connection table also needs explicit endpoints.

## Shared capacity

The [capacity checks](../../tests/connection_capacity.rs) enumerate all 64 subsets of the six directed keys on three particles. At each of 27 assignments of limits from zero to two, compare incident, outgoing and incoming capacity with independent counts by endpoint. Both traversal orders must give the same feasibility and first overfull particle. Other cases cover repeated endpoint keys, invalid declarations and multiple conflicts.

A prepared plan starts with connection 17 on BC. At one site per particle, proposing AB and BC exceeds B's capacity. Two failed attempts preserve the original checkpoint bytes. Raising B's limit to two allows AB to form with ID 18 while BC keeps ID 17. A separate proposal retires BC and accepts AB and CD with IDs 18 and 19 under unit limits. Restoring that archive and checking the same active set again preserves both IDs and the issue count.

## Formation selection

The [selection tests](../../tests/formation_selection.rs) use one site each at A, B, C and D. BC has highest priority. AB and CD have equal priority with AB first by event key. All six permutations must give the same result under the [declared rule](../../docs/CONNECTIONS.md#selecting-new-connections). Separate cases check tied alternatives, repeated lifetimes, intersecting incident and directional limits, duplicate keys and malformed proposals.

| Boundary | Priority | Maximum cardinality |
| --- | --- | --- |
| BC survives | BC keeps ID 17 | BC keeps ID 17 |
| BC retires and all three pairs compete | BC gets ID 18 | AB gets ID 18 and CD gets ID 19 |

Import the first boundary into a separately prepared host plan with reversed discovery order. The resulting archive must match an uninterrupted two-step batch byte for byte. The fixture records the rule in the model identifier and rejects cross-rule import. In a separate run with only one ID left, failure on the second winner leaves the previous checkpoint unchanged on both attempts.

The fixture uses local scratch for each boundary. The standalone API supports reuse. Compute-managed scratch, device execution and sustained cost remain unmeasured for this operation.

## Indexed connection trials

The [native tests](../../tests/connection_trials.rs) use the [two registered purposes](../../docs/CONNECTIONS.md#indexed-connection-trials) with root 71 and replicate zero. Check the exact uniform at boundary 12, item 9 by testing equality and the next larger binary64 probability. Repeat for two cases in the same pairing group after restoring the experiment record. Separate cases check zero, one, invalid probabilities, incompatible registrations, repeated endpoint pairs and duplicate event identities.

The [reference calculation](trial_reference.py) uses Python integers to reproduce the indexed words. It prints these binary64 sample bits and the complete 16-boundary trajectory. It reads no Rust output.

| Stream | Formation | Breakage |
| --- | --- | --- |
| Independent case `chain` | `3fdad96ab2ae06ce` | `3f971c7153757c00` |
| Paired group `test` | `3fe3a66a3c68cd3f` | `3fd5ecdd7032a56a` |

The [host transition](../../tests/formation_selection.rs) starts with ID 17 on BC, one site per particle and independent case `chain`. At every boundary from 0 to 15 it checks every live ID for breakage with probability 1/4. It tests AB, BC and CD with event keys 7, 9 and 8 for formation with probability 3/4. BC has priority 10, the others zero. The exact matcher maximizes the number of new connections. A broken pair can reform immediately with a fresh ID. The reference compares raw words with $2^{62}$ and $3 \times 2^{62}$ and enumerates all eight proposal subsets.

| Completed boundaries | AB | BC | CD |
| --- | --- | --- | --- |
| 1 | Empty | 17 | Empty |
| 2 and 3 | 18 | Empty | 19 |
| 4 | Empty | 20 | Empty |
| 16 | 27 | Empty | 26 |

Check every boundary against the reference. After three checks, restore the experiment and import the checkpoint into a fresh plan with both live and proposed rows reversed. Every subsequent archive must match ordinary stepping, and the last must also match a single 16-step batch. The fixture rejects a changed seed. A second-winner ID failure on retry and an exhausted boundary counter each preserve the preceding archive. These checks establish fixed-configuration host replay for the fixture. They do not measure rates, long-run distributions, CUDA execution or sustained cost.

## Paired lifetimes

The [paired replay test](../../tests/paired_connections.rs) compares A and B in group `test` with root 71 and replicate zero. Both runs start at boundary 10 with 17 IDs issued. Only B forms CD. Both then form AB, with different local IDs and a [shared experimental key](../../docs/CONNECTIONS.md#pairing-lifetimes-across-cases). The table gives each active link as (local ID, pairing key).

| Boundary just evaluated | AB in A | AB in B | CD in B |
| --- | --- | --- | --- |
| 10 | Empty | Empty | (18, 7) |
| 11 | (18, 9) | (19, 9) | (18, 7) |
| 12 | Empty | Empty | (18, 7) |
| 13 | (19, 10) | (20, 10) | (18, 7) |
| 14 | Empty | Empty | (18, 7) |

Breakage is tested at boundaries 12 and 14 with probability 1/2. The [integer reference](trial_reference.py) places the word for key 9 below the cutoff at 12 and above it at 14. The second AB lifetime uses key 10, which falls below the cutoff at 14. Reusing 9 after reformation would give the wrong result. Key 7 remains above the cutoff both times.

Restore each case into a fresh plan before each breakage check and reverse the live rows. Check the state against the table and compare full checkpoint bytes **within each case** against ordinary stepping and a five-step batch. The two models have distinct checkpoint identifiers despite sharing a stream. An attempt to load the other case's checkpoint must fail.

The [native checks](../../tests/connection_trials.rs) also cover repeated endpoints, duplicate keys, duplicate local IDs, incorrect binding modes and the strict threshold at the independently calculated sample. Independent cases retain the original ID-based draws.

## Connection impulses

The [native checks](../../tests/connection_impulses.rs) apply the [event law](../../docs/CONNECTIONS.md#impulses-on-accepted-connection-changes) to breakages and winners under each selection rule. They verify momentum balance with unequal masses, a directed one-sided impulse using a retired continuous image and pairing key, and clean reuse after errors. A rounding check uses two opposite pairs of contributions of magnitude $2^{54}$ followed by a unit contribution. Each cancels in the prescribed order, leaving the unit jump. The test checks all cyclic proposal orders with both input orders of the live pair.

The [host check](../../tests/impulse_boundary.rs) starts three unit masses at $(0,1.5,3)$ with velocities $(0.5,0,-0.5)$. Drift for one unit of time per step, then test the links AB and BC. Form at separation at most 1 and break at separation at least 2. Formation gives the second endpoint +1 momentum, breakage gives it −1 and the first endpoint receives the opposite. The simultaneous impulses cancel on B. The initial state has no links.

| Step | Positions | Velocities | IDs on AB and BC |
| --- | --- | --- | --- |
| 1 | (0.5, 1.5, 2.5) | (−0.5, 0, 0.5) | 1, 2 |
| 2 | (0, 1.5, 3) | (−0.5, 0, 0.5) | 1, 2 |
| 3 | (−0.5, 1.5, 3.5) | (0.5, 0, −0.5) | Empty |
| 4 | (0, 1.5, 3) | (0.5, 0, −0.5) | Empty |
| 5 | (0.5, 1.5, 2.5) | (−0.5, 0, 0.5) | 3, 4 |

Import step 2 outside formation range with both traversal orders reversed. Check each archive against uninterrupted execution and compare the final archive with one five-step batch. Give a second run only one remaining ID. Failure after preparing the velocities and assigning the first winner must preserve the initial archive on both attempts. This fixture checks timing and publication. Its jump magnitudes are test data.

## Persistent images

The [image tests](../../tests/connection_images.rs) compare the two [physical rules](../../docs/CONNECTIONS.md) on opposite sides of half a box length, then check a new formation at the same endpoints. Two-dimensional checks compare unwrapped motion with signed crossings on both axes. The standalone checks also run without the chain feature.

For restart, keep the first endpoint at 9 and move the second forward by 4 per step from 1 in a periodic box of length 10. The initial continuous offset is +1. After three steps the second point wraps to 3 and the offset becomes +2. At that boundary the nearest displacement is 4 and the continuous displacement is 14. Export the position and offset, import into an independently prepared plan and continue through another crossing. Both displacements and the checkpoint bytes match uninterrupted execution. An unrepresentable image update preserves the previous archive.

## Connection identity

The [identity check](../../tests/connection_identity.rs) starts two connections on one pair of particles. Each connection receives a fixed random mark using IndexedSplitMix64 v1 with resolved seed 71, purpose `w04.connection.mark.v1`, the connection ID as item and zero for step, component and draw. The test evaluates that mark again after moving the surviving connection to another row. Reversing candidate order must preserve the marks and checkpoint bytes.

| After step | First row | Second row | IDs issued |
| --- | --- | --- | --- |
| 1 | ID 2 | ID 1 | 2 |
| 2 | ID 1 | Empty | 2 |
| 3 | ID 1 | ID 3 | 3 |

A new run imports the step 2 checkpoint into a separately prepared plan before executing step 3. Two exhaustion checks cover a partly assigned batch and the retirement of the last possible ID. Each failure must preserve the previous archive. The sorted event keys and serial counter are local to this test.

## Connection timing

The [boundary check](../../tests/connection_boundary.rs) uses signed separation $q$, relative velocity $v$, unit reduced mass and a unit time step. At each classical RK4 stage the geometric contribution is $-3q$ for $|q| \le 1$ and zero elsewhere. An existing connection contributes an additional $-3q$ throughout the step. The integration reads the starting membership at every stage.

After integrating, form a connection if the pair is unconnected and $|q| \le 1$. Break an existing one if $|q| > 3/2$. The boundary transition reads the completed weighted RK4 result. Its changes first affect the following step. The initial state has no connections.

| Case | Initial $(q,v)$ | Four stage separations | Final $(q,v)$ | Connection at end |
| --- | --- | --- | --- | --- |
| Brief encounter | $(-2,5)$ | $-2,1/2,1/2,9/4$ | $(5/2,4)$ | Absent |
| Formation | $(-2,2)$ | $-2,-1,-1,3/2$ | $(1,4)$ | ID 1 |
| Following step | $(1,4)$ | $1,3,3/2,1/2$ | $(7/4,-2)$ | Retired |

All listed values are exactly representable in binary64. For the last two rows the final stage position and the integrated separation give different membership decisions. Check ordinary stepping, a two-step batch and a local restart between the two steps. Failure to assign the first ID must also discard the proposed motion.

The spring coefficients, thresholds and step size make these discrete checks easy to reproduce. They establish the ordering of the updates. The tests do not establish continuous event times, integration accuracy, neighbor search, CUDA execution or sustained performance.

## Deferred particle checks

The [field checks](../../tests/particle_fields.rs) use two particles and two spatial components to expose swapped axes despite equal extents. Clones of the two original axes pass. A new axis of either length fails. The kinetic energy of masses $(2,3)$ with velocities $(3,4)$ and $(0,2)$ is 31. An independent declaration and a grouped declaration share exactly two input fields and both yield 31.

For $m=2$ and $F=2(t-v)$ start at $t=0,x=1,v=0$ with unit steps. The two RK4 acceleration sequences are $(0,1/2,1/4,3/4)$ and $(5/8,13/16,23/32,29/32)$. The endpoints are $(9/8,3/8)$ and $(119/64,73/64)$. The live forces are $5/4$ and $55/32$, while the retained initial force stays zero. Ordinary stepping, a batch and portable restart agree on the second archive. An invalid mass supplied through the low-level binder and a step shorter than the clock can distinguish both fail before the law. A boundary that writes a non-finite velocity on step two must preserve the entire first boundary on retry.

## Coupled particle motion

The [native force checks](../../tests/particle_forces.rs) repeat the corner search with both traversals. Two particles of mass 2 reproduce the unit reduced mass in the [timing table](#connection-timing). The test checks every stage separation and both final positions and velocities. For a separate time-dependent law $a=t-v$, start at $x=1,v=0,t=0$ and take a unit step. The four accelerations are $0,1/2,1/4,3/4$ and the weighted result is $(9/8,3/8)$. The tests reject each stage in turn and reuse the workspace for free flight.

The [coupled host check](../../tests/particle_motion.rs) uses three unit masses in one open dimension in reduced units. Start at $x=(-2,0,2)$ with $v=(3,0,-3)$ and no links. Advance by $1/2$ using [particle RK4](../../docs/PARTICLES.md). Every pair at distance at most 1 contributes a zero-rest-length spring of stiffness 3. Each live connection contributes another spring of stiffness 3 throughout the step.

At the weighted endpoint break links longer than $3/2$. Every previously unconnected pair at distance at most 1 can form. Use maximum cardinality with incident capacities $(1,2,1)$. Rank AC first, then AB, then BC. Assign consecutive IDs from 1 to winners in rank order. On formation the second endpoint receives a signed impulse of $-1/2$ along the coordinate axis. On breakage it receives $+1/2$. The first receives the opposite. The fixture uses fixed endpoint order even when particles cross. These impulses test event ordering and impose no energy conservation rule.

For an independent reference, symmetry gives $x=(-q,0,q)$ and $v=(-u,0,u)$. The middle particle stays fixed. When both adjacent links share activity $b$ in $\{0,1\}$, the rightmost particle has acceleration

$$a(q)=-3q\left(b+\mathbf{1}_{|q|\le 1}+2\mathbf{1}_{|q|\le 1/2}\right).$$

The last term comes from AC. At the first boundary all three pairs are eligible. Only AB and BC together fill both available links. Use [rational arithmetic](particle_reference.py) for the reduced equation and handle both impulses by subtracting half the change in $b$ from the integrated speed.

| Step | $q$ | $u$ after impulses | IDs on AB, BC, AC | Last issued |
| --- | --- | --- | --- | --- |
| 1 | 1/2 | −31/8 | 1, 2, 0 | 2 |
| 2 | −159/128 | −285/128 | 1, 2, 0 | 2 |
| 3 | −29157/16384 | 11249/16384 | 0, 0, 0 | 2 |

Compare all entries at every step. Import the second archive, outside formation range, under a newly declared host plan with reversed connection rows and the other search implementation. Compare the final bytes with uninterrupted execution and a three-step batch. Failure while issuing the second ID must discard both motion and event updates. The [storage checks](../../tests/particle_storage.rs) verify native size calculations, overflow handling and rejection of oversized inputs before either event predicate runs.

## Host workspace admission

The [motion and boundary operations](../../tests/particle_motion.rs) each declare their own [per-run storage](../../docs/PARTICLES.md#per-run-storage). The fixture has three possible unordered pairs. A pair active at the start of a boundary cannot also propose a formation there. Motion leases its active rows from a managed pool and keeps an order index and six fixed RK4 tables. Indexed search also reserves a projection and a row of at most two indices. The boundary has a fixed maximum-cardinality solver and impulse table. It uses a second [managed pool](https://github.com/dingyisun0101/staged-compute/blob/83c2a079c3fb00784e082eaaf659a6f140baad7d/docs/CONTRACT.md#sharing-host-tables-under-memory-pressure) for active rows and candidate rows. At a boundary with $a$ active pairs it leases $a$ active slots and $3-a$ candidate slots. At all three boundaries the tables are rebuilt from current inputs.

For connection and candidate row sizes $R$ and $C$ the largest live mix within the boundary uses $3\max(R,C)$ bytes. Separate maxima would require $3R+3C$. The saving relies on this fixture's eligibility rule. A model that allows multiple lifetimes per pair or immediate replacement needs its own bound. Reducing the pool to one byte below the first three candidates fails on the first boundary and on retry. The checkpoint remains byte-identical. The solver's own internal work tables still use independent upper bounds.

The original position, velocity and lifetime fields occupy 80 bytes. Three masses and a physical clock add 32 bytes. Motion with its proposed clock needs 56 private bytes. The boundary velocity and ID outputs use another 56 bytes. Add the fixed RK4, ordering, search, solver and impulse workspaces to these 224 bytes. The motion pool reserves $3R$ bytes and the boundary pool reserves $3\max(R,C)$ bytes. With enough memory both caches stay private. Since motion releases its leases before the boundary starts, preparation can instead admit the larger reservation alone.

On the tested 64-bit build, the indexed plan used 2,118 logical bytes with independent caches and 1,974 with a shared cache. The difference equals three 48-byte connection rows. The direct and indexed plans at their minimum grants matched the rational trajectory and the full-grant batch. Importing the step-two checkpoint under the opposite cache policy reproduced the step-three archive in both directions.

Schema revision 3 includes mass, time and the distance version. Import rejects an otherwise identical record carrying the former revision 2 identity. The reference checks the clock at 0.5, 1.0 and 1.5 as well as the motion and link state. The test rejects a grant one byte smaller for each search method and checks that the difference between the two plans is exactly the index budget. This is logical numerical storage. The checks do not measure allocator calls, process memory, GPU execution or sustained performance.

### Connection order and host storage

The [row index check](../../src/boundary.rs) counts one read per ID when four rows keep their previous order. The [boundary checks](../../tests/particle_storage.rs) change IDs at fixed occupancy, reject duplicate IDs and paired keys before any event trial, and reuse the index after errors and length changes. The [network test](../../tests/spring_network.rs) primes the index with BC before AB, restores the opposite order at step two, then retires both links. Host and mixed execution each reproduce their uninterrupted checkpoint bytes.

The [allocation check](../../tests/radial_allocations.rs) uses four unit masses on a periodic line of length eight, positions $(-2,-1,0,1)$, velocities $(2,1,0,-1)$, unit steps, zero stiffness and no impulses. Nearest neighbors meet at steps 1, 9, 17 and 25. The middle pair ranks first. With one site per particle, priority accepts that pair and maximum cardinality accepts the two outer pairs. The formation radius is zero and the release radius is one. The links survive one more step and retire on the next. Kinetic energy stays at three.

The [host implementation](../../docs/PARTICLES.md#host-connection-storage) admits both private tables and a single shared table. On the tested 64-bit build the following logical reservations differ by three 48-byte connection rows. Each rule rejects a grant one byte below its shared minimum.

| Rule | Private bytes | Shared bytes |
| --- | ---: | ---: |
| Priority | 1,587 | 1,443 |
| Maximum cardinality | 2,486 | 2,342 |

For each rule and each layout the caller made zero Rust allocation or reallocation calls during all 32 steps and scalar energy observations, including first use. Each separately requested ID field copy triggered the counter. The check excludes instantiation, other threads and device allocations. The [timing evidence](../../docs/W04-NETWORK-RESULTS.md) predates these changes and applies to its frozen revision.

The three-particle reference also runs with both host layouts. Transferring a checkpoint at step two between them in either direction reproduces the uninterrupted step-three archive. Both layouts preserve the published state on ID exhaustion.

## Mixed spring networks

The [spring network tests](../../tests/spring_network.rs) run the coupled model above through the [public transition](../../docs/PARTICLES.md#persistent-spring-networks). The ID field uses priority order AC, AB, BC followed by the last issued ID. The first boundary gives `[0, 1, 2, 2]` for maximum cardinality and `[1, 0, 0, 1]` for priority on the host. The shared-table CPU and mixed maximum-cardinality runs match the rational positions, velocities, kinetic energies, times and IDs at all three boundaries. A three-step batch agrees with a restart from the second boundary on each provider. Explicit migration in each direction replays the first two steps and then the third before resuming at the second boundary. Ordinary cross-provider import fails.

The mixed provider keeps one table of live rows with its adjacency and reuses the rows during selection. The three-particle provider declares at most 32 bytes down, 64 bytes up and two synchronization points per step. Synthetic projections of 90,000 and 16,180 ps select mixed execution. Increasing the synchronization term selects the CPU. A required mixed plan fits the exact grant and rejects one byte less. A pure GPU requirement fails because selection runs on the CPU. With only one ID left, the second assignment fails on both attempts. The host preserves its initial state. Mixed execution rejects observation and checkpoint creation until restored.

The periodic test uses 257 particles in two dimensions with unequal masses. Two active slots share endpoints. The initial ID order differs from the slot order. One distant link breaks and a link across a periodic seam forms with ID 10. Compare both fields, time, kinetic energy and the lifetime record after one, three and four steps. This exercises two CUDA blocks, a nonconstant radial coefficient, zero impulses, a changed adjacency and subsequent reuse.

```sh
python3 tools/limited_run.py --record target/network-host.json -- cargo test --locked --release --features particles --test spring_network
python3 tools/limited_run.py --record target/network-mixed.json -- cargo test --locked --release --features particles,cuda --test spring_network -- --include-ignored --test-threads=1
```

The CUDA cases passed on the RTX 4090 using NVRTC 12.4. They check exact outputs, admission and recovery. The earlier [radial timing evidence](../../docs/W04-RESULTS.md) covers the original measured revision and excludes network selection and transfers.

A fresh consumer of [the implementation revision](https://github.com/dingyisun0101/staged-physics/tree/15c154089faa32723209de45f0aa675d4750465b) ran the documented three-particle program with the `particles` feature alone. The same consumer added `cuda`, a synthetic transfer estimate and `Required(Mixed)`, verified the provider name and reproduced the two ID assertions. Both builds used locked Git dependencies offline after resolution.

The [network timing protocol](NETWORK-PERFORMANCE.md) separates the cost of repeated exchanges and exact selection from setup. All 12 [recurring comparisons](../../docs/W04-NETWORK-RESULTS.md) passed. The [offline audit](audit_network.py) checks the archived outputs, placement, raw timings and acceptance bounds.
