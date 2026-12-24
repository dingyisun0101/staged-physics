//! A small checkpointable host fixture. Both operations allocate their
//! complete numerical scratch once per run under an exact grant.
#![cfg(feature = "particles")]

use staged_physics::{
    Axis, Connection, ConnectionBoundary, ConnectionCapacity, ConnectionEvent, ConnectionId,
    ConnectionImage, ConnectionImpulses, ConnectionOrder, Dimensionless, FormationCandidate,
    FormationRule, Impulse, LinearSpring, Masses, Model, PairImpulse, ParticleFields, ParticleRk4,
    Positions, RungeKutta4, SimulationTime, Velocities,
    compute::{
        CheckpointSchema, Error, ExecutionContext, Field, Inputs, Program, Result, Run, Workspace,
    },
    math::{CartesianSpace, Pair, PairMode, PairWorkspace},
};

struct Fixture {
    run: Run,
    schema: CheckpointSchema,
    x: Positions<Dimensionless>,
    v: Velocities<Dimensionless>,
    time: SimulationTime<Dimensionless>,
    ids: Field<u64>,
    bytes: usize,
}

// Three unordered pairs and at most one lifetime or proposal per pair.
const PAIRS: usize = 3;
const RULE: FormationRule = FormationRule::MaximumCardinality;

fn table<T>() -> Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(PAIRS)
        .map_err(|_| Error::AllocationFailed)?;
    Ok(values)
}

struct Motion {
    rows: Vec<Connection<1>>,
    order: ConnectionOrder,
    search: Option<PairWorkspace>,
}

impl Motion {
    fn bytes(indexed: bool) -> usize {
        size_of::<[Connection<1>; PAIRS]>()
            + ConnectionOrder::storage_bytes(PAIRS).unwrap()
            + if indexed {
                PairWorkspace::storage_bytes(3).unwrap()
            } else {
                0
            }
    }

    fn workspace(indexed: bool) -> Workspace<Self> {
        Workspace::new(Self::bytes(indexed), move || {
            Ok(Self {
                rows: table()?,
                order: ConnectionOrder::bounded(PAIRS).map_err(|_| Error::AllocationFailed)?,
                search: indexed
                    .then(|| PairWorkspace::new(3))
                    .transpose()
                    .map_err(|_| Error::AllocationFailed)?,
            })
        })
    }
}

struct Boundary {
    rows: Vec<Connection<1>>,
    candidates: Vec<FormationCandidate>,
    boundary: ConnectionBoundary,
    jumps: ConnectionImpulses<1>,
}

impl Boundary {
    fn bytes() -> usize {
        size_of::<[Connection<1>; PAIRS]>()
            + size_of::<[FormationCandidate; PAIRS]>()
            + ConnectionBoundary::storage_bytes(RULE, 3, PAIRS, PAIRS).unwrap()
            + ConnectionImpulses::<1>::storage_bytes(3).unwrap()
    }

    fn workspace() -> Workspace<Self> {
        Workspace::new(Self::bytes(), || {
            Ok(Self {
                rows: table()?,
                candidates: table()?,
                boundary: ConnectionBoundary::bounded(RULE, 3, PAIRS, PAIRS)
                    .map_err(|_| Error::AllocationFailed)?,
                jumps: ConnectionImpulses::new(3).map_err(|_| Error::AllocationFailed)?,
            })
        })
    }
}

// The fixture fixes the three endpoint keys, so storing a zero for absent
// or the current ID in each slot suffices. Slot 3 is the issue counter.
fn links(rows: &mut Vec<Connection<1>>, pairs: [Pair; PAIRS], ids: &[u64], reverse: bool) {
    rows.clear();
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
}

impl Fixture {
    fn new(indexed: bool, reverse: bool, issued: u64) -> Result<Self> {
        let space = CartesianSpace::<1>::open().unwrap();
        let pairs = [(0, 1), (1, 2), (0, 2)].map(|(a, b)| PairMode::Unordered.pair(a, b).unwrap());
        let spring = LinearSpring::new(3.0).unwrap();
        let model = Model::declare(Dimensionless);
        let n = Axis::with_length(3)?;
        let d = Axis::with_length(1)?;
        let mut x = Positions::declare(&model, &n, &d)?;
        let mut v = Velocities::declare(&model, &n, &d)?;
        let m = Masses::declare(&model, &n)?;
        let mut time = SimulationTime::declare(&model)?;
        let mut ids = Field::<u64>::new([4])?;
        let mut particles = ParticleFields::<_, 1>::new(&mut x, &mut v, &m)?;
        let motion = particles
            .dynamics_with(
                &mut time,
                &ids,
                Motion::workspace(indexed),
                move |trial, old, work| {
                    let Motion {
                        rows,
                        order,
                        search,
                    } = work;
                    links(rows, pairs, old, reverse);
                    let active = order
                        .by_id(rows)
                        .map_err(|_| Error::Kernel("connection IDs"))?;
                    trial.forces(|sum| {
                        if let Some(index) = search {
                            sum.indexed_neighbors(
                                &space,
                                1.0,
                                PairMode::Unordered,
                                index,
                                |hit| Ok(spring.pair_force(hit.displacement)),
                            )?;
                        } else {
                            sum.neighbors(&space, 1.0, PairMode::Unordered, |hit| {
                                Ok(spring.pair_force(hit.displacement))
                            })?;
                        }
                        sum.connections(&space, active, |_, d| Ok(spring.pair_force(d)))
                    })
                },
            )
            .integrate(RungeKutta4, 0.5)?;
        let boundary = particles.boundary_with(
            &mut ids,
            time.field(),
            Boundary::workspace(),
            move |state, old, t, (after, next), work| {
                assert!(t[0] >= 0.5);
                let Boundary {
                    rows,
                    candidates,
                    boundary,
                    jumps,
                } = work;
                let points = state.positions();
                links(rows, pairs, old, reverse);
                let row = |pair| pairs.iter().position(|&p| p == pair).unwrap();
                let near = space
                    .neighbors(points, 1.0)
                    .map_err(|_| Error::Kernel("endpoint geometry"))?;
                candidates.clear();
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
                let changes = boundary
                    .resolve(
                        RULE,
                        &[ConnectionCapacity::Incident(&[1, 2, 1])],
                        rows,
                        candidates,
                        |link| link.displacement(&space, points).unwrap()[0].abs() > 1.5,
                        |_| true,
                    )
                    .map_err(|_| Error::Kernel("connection changes"))?;
                let velocities = jumps
                    .velocities_for(&changes, state, |event| {
                        Ok(PairImpulse::balanced([Impulse(match event {
                            ConnectionEvent::Formation(_) => -0.5,
                            ConnectionEvent::Breakage { .. } => 0.5,
                        })]))
                    })
                    .map_err(|_| Error::Kernel("connection impulses"))?;
                after.copy_from_slice(velocities);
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
        )?;
        let program = Program::declare().transition(motion).transition(boundary);
        // 112 input bytes plus 56 each for motion with time and the boundary.
        let bytes = 224
            + ParticleRk4::<1>::storage_bytes(3).unwrap()
            + Motion::bytes(indexed)
            + Boundary::bytes();
        assert!(
            matches!(program.prepare(&ExecutionContext::declare().memory_limit(bytes-1)),
            Err(Error::MemoryLimit{required,..}) if required == bytes)
        );
        let plan = program.prepare(&ExecutionContext::declare().memory_limit(bytes))?;
        assert_eq!(plan.storage_bytes(), bytes);
        let mut schema = plan.checkpoint_schema("w04-coupled-particles", 2)?;
        schema.field("positions", x.field())?;
        schema.field("velocities", v.field())?;
        schema.field("masses", m.field())?;
        schema.field("time", time.field())?;
        schema.field("lifetimes", &ids)?;
        let mut input = Inputs::new();
        x.bind(&mut input, [-2.0, 0.0, 2.0])?;
        v.bind(&mut input, [3.0, 0.0, -3.0])?;
        m.bind(&mut input, [1.0; 3])?;
        time.bind(&mut input, 0.0)?;
        input.bind(&ids, [0, 0, 0, issued])?;
        Ok(Self {
            run: plan.instantiate(input)?,
            schema,
            x,
            v,
            time,
            ids,
            bytes,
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
    assert_eq!(
        indexed.bytes - direct.bytes,
        PairWorkspace::storage_bytes(3).unwrap()
    );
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
        assert_eq!(direct.run.observe(direct.x.field())?, [-q, 0.0, q]);
        assert_eq!(direct.run.observe(direct.v.field())?, [-u, 0.0, u]);
        assert_eq!(direct.run.observe(&direct.ids)?, ids);
        assert_eq!(
            direct.run.observe(direct.time.field())?,
            [[0.5], [1.0], [1.5]][step]
        );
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
