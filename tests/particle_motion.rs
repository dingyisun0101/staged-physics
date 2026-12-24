//! Couple the native laws in a small, checkpointable host fixture. Scratch
//! is local to each test callback pending compute-managed run workspaces.
#![cfg(feature = "chain")]

use staged_physics::{
    Connection, ConnectionBoundary, ConnectionCapacity, ConnectionEvent, ConnectionId,
    ConnectionImage, ConnectionImpulses, ConnectionOrder, FormationCandidate, FormationRule,
    Impulse, LinearSpring, Mass, PairImpulse, ParticleRk4, Particles, TimeStep,
    compute::{
        CheckpointSchema, Error, ExecutionContext, Field, Inputs, Program, Result, Run, Transition,
    },
    math::{CartesianSpace, Pair, PairMode, PairWorkspace},
};

struct Fixture {
    run: Run,
    schema: CheckpointSchema,
    x: Field<f64>,
    v: Field<f64>,
    ids: Field<u64>,
}

const MASSES: [Mass; 3] = [Mass(1.0); 3];

// The fixture fixes the three endpoint keys, so storing a zero for absent
// or the current ID in each slot suffices. Slot 3 is the issue counter.
fn links(pairs: [Pair; 3], ids: &[u64], reverse: bool) -> Vec<Connection<1>> {
    let mut rows = Vec::new();
    for (pair, &id) in pairs.into_iter().zip(ids) {
        if id != 0 {
            rows.push(Connection::new(
                ConnectionId(id),
                pair,
                ConnectionImage::Nearest,
            ));
        }
    }
    if reverse {
        rows.reverse();
    }
    rows
}

impl Fixture {
    fn new(indexed: bool, reverse: bool, issued: u64) -> Result<Self> {
        let space = CartesianSpace::<1>::open().unwrap();
        let pairs = [(0, 1), (1, 2), (0, 2)].map(|(a, b)| PairMode::Unordered.pair(a, b).unwrap());
        let spring = LinearSpring::new(3.0).unwrap();
        let mut x = Field::<f64>::new([3, 1])?;
        let mut v = Field::<f64>::new([3, 1])?;
        let mut ids = Field::<u64>::new([4])?;

        let motion = Transition::simultaneous((&mut x, &mut v), |(mut x, mut v)| {
            x.update_pair_with(
                &mut v,
                "particle motion",
                &ids,
                move |(x, v), old, (qx, qv)| {
                    let rows = links(pairs, old, reverse);
                    let mut order = ConnectionOrder::default();
                    let active = order
                        .by_id(&rows)
                        .map_err(|_| Error::Kernel("connection IDs"))?;
                    let state = Particles::new(x.as_chunks::<1>().0, v.as_chunks::<1>().0, &MASSES)
                        .map_err(|_| Error::Kernel("particle state"))?;
                    let mut search = PairWorkspace::new(3).unwrap();
                    let mut rk = ParticleRk4::new(3).unwrap();
                    // The force is autonomous, so use time relative to the step.
                    let next = rk
                        .advance(state, 0.0, TimeStep(0.5), |sum| {
                            if indexed {
                                sum.indexed_neighbors(
                                    &space,
                                    1.0,
                                    PairMode::Unordered,
                                    &mut search,
                                    |hit| Ok(spring.pair_force(hit.displacement)),
                                )?;
                            } else {
                                sum.neighbors(&space, 1.0, PairMode::Unordered, |hit| {
                                    Ok(spring.pair_force(hit.displacement))
                                })?;
                            }
                            sum.connections(&space, active, |_, d| Ok(spring.pair_force(d)))
                        })
                        .map_err(|_| Error::Kernel("particle motion"))?;
                    qx.copy_from_slice(next.positions.as_flattened());
                    qv.copy_from_slice(next.velocities.as_flattened());
                    Ok(())
                },
            )
        })?;

        let boundary = Transition::simultaneous((&mut v, &mut ids), |(mut v, mut ids)| {
            v.update_pair_with(
                &mut ids,
                "connection changes",
                &x,
                move |(v, old), x, (after, next)| {
                    let points = x.as_chunks::<1>().0;
                    let active = links(pairs, old, reverse);
                    let row = |pair| pairs.iter().position(|&p| p == pair).unwrap();
                    let near = space
                        .neighbors(points, 1.0)
                        .map_err(|_| Error::Kernel("endpoint geometry"))?;
                    let mut candidates = Vec::new();
                    for hit in near.pairs(PairMode::Unordered) {
                        let i = row(hit.pair);
                        if old[i] == 0 {
                            candidates.push(FormationCandidate {
                                pair: hit.pair,
                                key: [1, 2, 0][i],
                                priority: 0,
                            });
                        }
                    }
                    if reverse {
                        candidates.reverse();
                    }
                    let mut boundary = ConnectionBoundary::new(3).unwrap();
                    let changes = boundary
                        .resolve(
                            FormationRule::MaximumCardinality,
                            &[ConnectionCapacity::Incident(&[1, 2, 1])],
                            &active,
                            &candidates,
                            |link| link.displacement(&space, points).unwrap()[0].abs() > 1.5,
                            |_| true,
                        )
                        .map_err(|_| Error::Kernel("connection changes"))?;
                    let mut jumps = ConnectionImpulses::new(3).unwrap();
                    let velocities = jumps
                        .velocities(&changes, &MASSES, v.as_chunks::<1>().0, |event| {
                            Ok(PairImpulse::balanced([Impulse(match event {
                                ConnectionEvent::Formation(_) => -0.5,
                                ConnectionEvent::Breakage { .. } => 0.5,
                            })]))
                        })
                        .map_err(|_| Error::Kernel("connection impulses"))?;
                    after.copy_from_slice(velocities.as_flattened());
                    next.copy_from_slice(old);
                    for id in &mut next[..3] {
                        if changes.breakages().contains(&ConnectionId(*id)) {
                            *id = 0;
                        }
                    }
                    for event in changes.formations() {
                        next[3] = next[3]
                            .checked_add(1)
                            .ok_or(Error::Kernel("ID exhaustion"))?;
                        next[row(event.pair)] = next[3];
                    }
                    Ok(())
                },
            )
        })?;
        let plan = Program::declare()
            .transition(motion)
            .transition(boundary)
            .prepare(&ExecutionContext::declare())?;
        let mut schema = plan.checkpoint_schema("w04-coupled-particles", 1)?;
        schema.field("positions", &x)?;
        schema.field("velocities", &v)?;
        schema.field("lifetimes", &ids)?;
        let mut input = Inputs::new();
        input.bind_shaped(&x, [3, 1], [-2.0, 0.0, 2.0])?;
        input.bind_shaped(&v, [3, 1], [3.0, 0.0, -3.0])?;
        input.bind(&ids, [0, 0, 0, issued])?;
        Ok(Self {
            run: plan.instantiate(input)?,
            schema,
            x,
            v,
            ids,
        })
    }

    fn bytes(&self) -> Result<Vec<u8>> {
        self.schema.export(&self.run.checkpoint()?)
    }
}

#[test]
fn coupled_springs_selection_and_impulses_match_the_rational_reference() -> Result<()> {
    let mut direct = Fixture::new(false, false, 0)?;
    let mut indexed = Fixture::new(true, true, 0)?;
    let mut batch = Fixture::new(true, false, 0)?;
    batch.run.execute_steps(3)?;
    // Derived in verification/w04/particle_reference.py from a single
    // signed coordinate. No spatial search, matching or table machinery.
    for (step, (q, u, ids)) in [
        (0.5, -31.0 / 8.0, [1, 2, 0, 2]),
        (-159.0 / 128.0, -285.0 / 128.0, [1, 2, 0, 2]),
        (-29157.0 / 16384.0, 11249.0 / 16384.0, [0, 0, 0, 2]),
    ]
    .into_iter()
    .enumerate()
    {
        if step == 2 {
            indexed = Fixture::new(true, true, 0)?;
            indexed.run = indexed.schema.import(&direct.bytes()?)?.into_run()?;
        }
        direct.run.execute()?;
        indexed.run.execute()?;
        assert_eq!(direct.run.observe(&direct.x)?, [-q, 0.0, q]);
        assert_eq!(direct.run.observe(&direct.v)?, [-u, 0.0, u]);
        assert_eq!(direct.run.observe(&direct.ids)?, ids);
        assert_eq!(direct.bytes()?, indexed.bytes()?);
    }
    assert_eq!(direct.bytes()?, batch.bytes()?);
    Ok(())
}

#[test]
fn failed_assignment_rolls_back_weighted_motion_and_impulses() -> Result<()> {
    let mut fixture = Fixture::new(true, true, u64::MAX - 1)?;
    let before = fixture.bytes()?;
    for _ in 0..2 {
        assert!(
            matches!(fixture.run.execute(), Err(Error::Execution {completed_steps:0,cause,..}) if *cause == Error::Kernel("ID exhaustion"))
        );
        assert_eq!(fixture.bytes()?, before);
    }
    Ok(())
}
