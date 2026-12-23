# Independently usable physical layers

An arrow means the higher component consumes the lower capability. It does not
require users to construct every intermediate component.

```mermaid
flowchart BT
    compute[staged-compute] --> math[staged-math]
    math --> state[Physical state]
    state --> law[Physical laws]
    state --> interaction[Interactions]
    law --> interaction
    state --> evolution[Evolution]
    interaction --> evolution
    state --> observable[Observables]
    law --> observable
    evolution --> model[Composed models]
    interaction --> model
    observable --> model
    model --> project[Project-specific science]
```

| Module | Owns | Independent use |
| --- | --- | --- |
| state | Physical schemas, fixed role axes, clocks, particle roles, category populations | Declare and initialize physical data, without laws/integration |
| law | Hooke and power-law scalar relations and admissibility | Evaluate a physical force with no particles or model |
| interaction | Ordered force assembly, physical box constraints, spring topology changes, categorical events, strict thresholds | Apply one interaction without an integrator |
| evolution | Euler variants, Langevin substeps and physical clock advancement | Advance compatible state without any prescribed force network |
| observable | Kinetic quantities and exact integral Hamiltonian | Measure state without running evolution |
| model | Optional explicit compositions of public lower operations | Assemble a small physical system with the same lower algorithms |

Native specialization and workspace adaptation are private glue to public math
capabilities. They own no numerical representation, scheduler or pool. Rust visibility
restricts fields and implementation modules. A source dependency audit supplements
visibility because Rust does not enforce sibling import direction automatically.

All numeric state is held in mathematical owners. Preparation selects f32/f64 and
independent exact integer widths before loops. The physical CPU kernels are one
checked effect boundary per complete algorithm, not one graph node per particle or
event. The same-start/coupled-write and ordered/simultaneous semantics come from math.
No parallel historical implementation is hidden inside a composed model.

Independent thermostat particle rows borrow math's admitted CPU scope for large
outputs. They keep their global indexed random coordinates and publish only after
every row succeeds; the lowest failing row chunk determines the error. This is
internal algorithm execution, not a physical worker pool or another user API.
Ordered force folds and ecological events retain their original ordering.

Current spatial caches are reconstructed from current positions each call. Optional
`SpringRemodeling::with_search_bounds` reuses existing mathematical box bounds to
preserve a model's cell partition and deterministic candidate order. Without them,
the box follows the current position extent. Distance tests remain explicit;
structural edges are protected, dead/rigid particles do not heal, and freed slots
are reused in checkpointed LIFO order. Independent breaking and healing effects
compose using ordinary ordered plans. Exhaustion of
fixed declared edge capacity is an error. No dynamic dtype/shape rebinding occurs.

Topology and Ising duplicate validation use independently sorted derived indices;
they preserve the authoritative edge order. Spring kernels retain an admitted
per-run uniqueness proof for unchanged active endpoint slots. Deletions preserve
that proof; new or edited active slots trigger full validation. Factories rebuild
these derived caches on launch or restore, and current physical values remain
validated on every execution. Healing uses an admitted connection
membership index while preserving spatial candidate and LIFO slot order. Categorical
batches use admitted count/index workspaces. [Performance qualification](PERFORMANCE.md)
records measured costs and remaining gates; algorithm changes alone do not pass it. Continuous periodic minimum-image
interactions, physical units algebra and arbitrary callback-to-CUDA translation are
not implemented. Projects retain model-specific policies and experiment scheduling.

An optional exact native endpoint snapshot accelerates the existing validation
cache. It compares current represented values and active flags, then reuses only
addresses proved equal to that current source. It does not use hashes or guessed
object revisions. Edits outside the proven set are checked again, including edits
made while a slot was inactive. A declined cache allocation keeps the original
checked path. Both caches are derived and rebuilt after restore.
