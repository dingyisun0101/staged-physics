# staged-physics

The [W01 reference and native baselines](verification/w01/README.md) cover the refactor’s first spring-chain workload. The library described below is the earlier implementation. The reference is independent of that library.

Composable physical state, laws, interactions and evolution over staged mathematics.
MIT licensed; independent repository. The physical layers support the migrated
OmniFluid, DSES and Fandong numerical cores. Qualification receipts distinguish
focused correctness, downstream comparisons, measured performance and remaining
production Workflow integration limits.

Each layer is independently usable. A spring law needs no particle system; an
observable needs no integrator. Composed models reuse the same public lower-layer
operations. Physics has no worker pool, numeric storage engine or duplicate codec.

Start with `use staged_physics::prelude::*;`. Enable only the families needed:
`particles`, `categorical`, `networks`, `stochastic`. `cpu` enables numerical execution;
`cuda` forwards math's optional backend. The dense linear spring model uses math's
automatic CPU/CUDA placement. Custom physics callbacks run on CPU. Ordinary
users import no backend implementation crates.

- [Layer diagram and independent modules](docs/ARCHITECTURE.md)
- [Layer, ownership and lifecycle contract](docs/CONTRACT.md)
- [Equations, conventions and scientific correspondence](docs/MODEL.md)
- [User API and direct/composed examples](docs/TUTORIAL.md)
- [Composition and effect ownership](docs/ERGONOMICS.md)
- [Coverage and qualification](docs/VERIFICATION.md)
- [Independent stack review and fixes](docs/STACK-REVIEW-FIXES.md)

Development pins an exact staged-math Git revision, which selects one exact
staged-compute revision. This crate is not yet published. Build with the committed
lockfile to retain qualified dependency versions. Earlier registry/package receipts
describe their recorded sources; they do not qualify this development tree for
registry publication.
Repository development uses Rust 1.100.1, pinned in `rust-toolchain.toml`;
the minimum supported Rust version remains 1.97.
The prepared execution pattern passes the rough performance gate; the preserved
legacy adapter's per-step host projection cost is documented separately.


[Performance qualification](docs/PERFORMANCE.md) lists the opt-in operation and
project workloads, setup and observation cadence, actual backend reporting and
remaining adapter limits.
