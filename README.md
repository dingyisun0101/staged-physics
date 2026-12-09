# staged-physics

Composable physical state, laws, interactions and evolution over staged mathematics.
MIT licensed; independent repository. Development phases 1–2 establish the physical
contracts and focused numerical components. Production downstream migration and
performance/release qualification are subsequent phases.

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

The math dependency is pinned to its checked resident-kernel revision. This crate
is not yet published; the required math change must be released before publication.
Build with the committed lockfile to retain qualified dependency versions.
