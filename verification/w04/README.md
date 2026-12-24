# W04 · Particle interactions on the host

The geometry check moves three particles. The two connection checks isolate the history of one pair. Run them from the physics repository with the `chain` feature, which enables the math and compute dependencies used by the tests.

```sh
python3 tools/limited_run.py --record target/w04-host.json -- cargo test --release --locked --features chain --test particle_geometry --test connection_identity --test connection_boundary
```

## Open and periodic geometry

The [geometric force check](../../tests/particle_geometry.rs) uses one position tensor with a particle axis of length three and a component axis of length two. Two live measurements read that tensor from the same prepared plan. Both visit all three pairs and apply a spring of stiffness 2 when the distance is at most 1.5. One uses open space, the other a [periodic box](https://github.com/dingyisun0101/staged-math/blob/6a6d37d1aefc5e07c50124aac409a95bf4133a42/docs/CONTRACT.md#open-and-periodic-space) of lengths 10 and 8.

Particle 0 starts at $(0.5,0.5)$ and moves two units along the first axis each step. Particles 1 and 2 stay at $(9.5,7.5)$ and $(3.5,1.5)$. The table gives the expected partner and force on particle 0. The partner receives the opposite force.

| Step | Open space | Periodic box |
| --- | --- | --- |
| 0 | None | Particle 1, $(-2,-2)$ |
| 1 | Particle 2, $(2,2)$ | Particle 2, $(2,2)$ |
| 2 | Particle 2, $(-2,2)$ | Particle 2, $(-2,2)$ |
| 3 | None | None |

The periodic measurement initially finds a neighbor across both faces without changing the stored coordinates. This test uses a direct pair loop. It leaves spatial indexing and the treatment of persistent connections across periodic faces open.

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
