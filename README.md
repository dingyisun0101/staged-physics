# staged-physics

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
`cuda` forwards math's optional backend, with custom physics kernels using CPU
fallback. Ordinary users import no backend implementation crates.

- [Layer diagram and independent modules](docs/ARCHITECTURE.md)
- [Layer, ownership and lifecycle contract](docs/CONTRACT.md)
- [Equations, conventions and scientific correspondence](docs/MODEL.md)
- [User API and direct/composed examples](docs/TUTORIAL.md)
- [Composition and effect ownership](docs/ERGONOMICS.md)
- [Coverage and qualification](docs/VERIFICATION.md)

The math dependency is pinned to registry release 0.2.0. This crate is not yet
published while its final downstream/performance gates are completed. Build with
the committed lockfile to retain qualified dependency versions.


[Performance qualification](docs/PERFORMANCE.md) lists the opt-in operation and
project workloads, actual backend reporting and current unpassed gates.
