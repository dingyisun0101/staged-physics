//! A checkpointable host fixture. Motion and the following boundary can
//! share managed rows while their fixed workspaces remain independent.
#![cfg(feature = "particles")]

use staged_physics::{
    Axis, Connection, ConnectionBoundary, ConnectionCapacity, ConnectionEvent, ConnectionId,
    ConnectionImage, ConnectionImpulses, ConnectionOrder, Dimensionless, FormationCandidate,
    FormationRule, Impulse, LinearSpring, Masses, Model, PairImpulse, ParticleFields, ParticleRk4,
    Positions, RungeKutta4, SimulationTime, Velocities,
    compute::{
        CheckpointSchema, Error, ExecutionContext, Field, Inputs, Result, Run, ScratchPool,
        Workspace,
    },
    math::{CartesianSpace, DISTANCE_VERSION, Pair, PairMode, PairWorkspace},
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

struct Motion {
    order: ConnectionOrder,
    search: Option<PairWorkspace>,
}

impl Motion {
    const ROW_BYTES: usize = size_of::<[Connection<1>; PAIRS]>();

    fn fixed_bytes(indexed: bool) -> usize {
        ConnectionOrder::storage_bytes(PAIRS).unwrap()
            + if indexed {
                PairWorkspace::storage_bytes(3).unwrap()
            } else {
                0
            }
    }

    fn workspace(indexed: bool) -> Result<Workspace<(Self, ScratchPool)>> {
        Workspace::new(Self::fixed_bytes(indexed), move || {
            Ok(Self {
                order: ConnectionOrder::bounded(PAIRS).map_err(|_| Error::AllocationFailed)?,
                search: indexed
                    .then(|| PairWorkspace::new(3))
                    .transpose()
                    .map_err(|_| Error::AllocationFailed)?,
            })
        })
        .zip(ScratchPool::workspace(Self::ROW_BYTES))
    }
}

struct Boundary {
    boundary: ConnectionBoundary,
    jumps: ConnectionImpulses<1>,
}

impl Boundary {
    // Each pair can be active or eligible for formation, never both.
    fn row_bytes() -> usize {
        PAIRS * size_of::<Connection<1>>().max(size_of::<FormationCandidate>())
    }

    fn fixed_bytes() -> usize {
        ConnectionBoundary::storage_bytes(RULE, 3, PAIRS, PAIRS).unwrap()
            + ConnectionImpulses::<1>::storage_bytes(3).unwrap()
    }

    fn workspace(bytes: usize) -> Result<Workspace<(Self, ScratchPool)>> {
        Workspace::new(Self::fixed_bytes(), || {
            Ok(Self {
                boundary: ConnectionBoundary::bounded(RULE, 3, PAIRS, PAIRS)
                    .map_err(|_| Error::AllocationFailed)?,
                jumps: ConnectionImpulses::new(3).map_err(|_| Error::AllocationFailed)?,
            })
        })
        .zip(ScratchPool::workspace(bytes))
    }
}

// The fixture fixes the three endpoint keys, so storing a zero for absent
// or the current ID in each slot suffices. Slot 3 is the issue counter.
fn links(pairs: [Pair; PAIRS], ids: &[u64]) -> impl Iterator<Item = Connection<1>> {
    pairs
        .into_iter()
        .zip(ids)
        .filter(|&(_, &id)| id != 0)
        .map(|(pair, &id)| Connection::new(ConnectionId(id), pair, ConnectionImage::Nearest))
}

impl Fixture {
    fn new(indexed: bool, reverse: bool, issued: u64) -> Result<Self> {
        Self::with_pool(indexed, reverse, issued, Boundary::row_bytes(), 0)
    }

    fn with_pool(
        indexed: bool,
        reverse: bool,
        issued: u64,
        pool_bytes: usize,
        extra: usize,
    ) -> Result<Self> {
        let space = CartesianSpace::<1>::open().unwrap();
        let pairs = [(0, 1), (1, 2), (0, 2)].map(|(a, b)| PairMode::Unordered.pair(a, b).unwrap());
        let spring = LinearSpring::new(3.0).unwrap();
        let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
        let n = Axis::with_length(3)?;
        let d = Axis::with_length(1)?;
        let mut x = Positions::declare(&model, &n, &d)?;
        let mut v = Velocities::declare(&model, &n, &d)?;
        let m = Masses::declare(&model, &n)?;
        let mut time = SimulationTime::declare(&model)?;
        let mut ids = crate::resolved::manifest().field(staged_physics::compute::Counter, [4])?;
        let mut particles = ParticleFields::<_, 1>::new(&mut x, &mut v, &m)?;
        let motion = particles
            .dynamics_with(
                &mut time,
                &ids,
                Motion::workspace(indexed)?,
                move |trial, old, (work, pool)| {
                    let Motion { order, search } = work;
                    let mut rows = pool.table::<Connection<1>>(links(pairs, old).count())?;
                    for row in links(pairs, old) {
                        rows.push(row)?;
                    }
                    if reverse {
                        rows.reverse();
                    }
                    let active = order
                        .by_id(&rows)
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
            Boundary::workspace(pool_bytes)?,
            move |state, old, t, (after, next), (work, pool)| {
                assert!(t[0] >= 0.5);
                let Boundary { boundary, jumps } = work;
                let points = state.positions();
                let count = links(pairs, old).count();
                let mut rows = pool.table::<Connection<1>>(count)?;
                let mut candidates = pool.table::<FormationCandidate>(PAIRS - count)?;
                for link in links(pairs, old) {
                    rows.push(link)?;
                }
                if reverse {
                    rows.reverse();
                }
                let row = |pair| pairs.iter().position(|&p| p == pair).unwrap();
                let near = space
                    .neighbors(points, 1.0)
                    .map_err(|_| Error::Kernel("endpoint geometry"))?;
                for hit in near.pairs(PairMode::Unordered) {
                    let i = row(hit.pair);
                    if old[i] == 0 {
                        candidates.push(FormationCandidate {
                            pair: hit.pair,
                            key: [1, 2, 0][i],
                            priority: 0,
                        })?;
                    }
                }
                if reverse {
                    candidates.reverse();
                }
                let changes = boundary
                    .resolve(
                        RULE,
                        &[ConnectionCapacity::Incident(&[1, 2, 1])],
                        &rows,
                        &candidates,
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
        let program = crate::resolved::manifest()
            .program()
            .transition(motion)
            .transition(boundary);
        // 112 input bytes plus 56 each for motion with time and the boundary.
        let fixed = 224
            + ParticleRk4::<1>::storage_bytes(3).unwrap()
            + Motion::fixed_bytes(indexed)
            + Boundary::fixed_bytes();
        let minimum = fixed + Motion::ROW_BYTES.max(pool_bytes);
        let separate = fixed + Motion::ROW_BYTES + pool_bytes;
        assert_eq!(
            program
                .prepare(&ExecutionContext::declare())?
                .storage_bytes(),
            separate
        );
        assert!(
            matches!(program.prepare(&ExecutionContext::declare().memory_limit(minimum-1)),
            Err(Error::MemoryLimit{required,..}) if required == minimum)
        );
        let bytes = minimum + extra;
        let plan = program.prepare(&ExecutionContext::declare().memory_limit(bytes))?;
        assert_eq!(plan.storage_bytes(), bytes);
        let schema_for = |name: &str, revision| -> Result<CheckpointSchema> {
            let mut schema = plan.checkpoint_schema(name, revision)?;
            schema.field("positions", x.field())?;
            schema.field("velocities", v.field())?;
            schema.field("masses", m.field())?;
            schema.field("time", time.field())?;
            schema.field("lifetimes", &ids)?;
            Ok(schema)
        };
        let schema = schema_for(&format!("w04-coupled-particles-{DISTANCE_VERSION}"), 3)?;
        let mut input = Inputs::new();
        x.bind(&mut input, [-2.0, 0.0, 2.0])?;
        v.bind(&mut input, [3.0, 0.0, -3.0])?;
        m.bind(&mut input, [1.0; 3])?;
        time.bind(&mut input, 0.0)?;
        input.bind(&ids, [0, 0, 0, issued])?;
        let run = plan.instantiate(input)?;
        // Even an otherwise identical archive with the old arithmetic
        // contract must be rejected before interpreting its state.
        let legacy = schema_for("w04-coupled-particles", 2)?;
        assert!(matches!(
            schema.import(&legacy.export(&run.checkpoint()?)?),
            Err(Error::IncompatibleCheckpoint)
        ));
        Ok(Self {
            run,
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
    let mut batch = Fixture::with_pool(true, false, 0, Boundary::row_bytes(), Motion::ROW_BYTES)?;
    assert_eq!(batch.bytes - indexed.bytes, Motion::ROW_BYTES);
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
fn cache_grant_can_change_on_checkpoint_import() -> Result<()> {
    let private = || Fixture::with_pool(true, false, 0, Boundary::row_bytes(), Motion::ROW_BYTES);
    let shared = || Fixture::new(true, false, 0);
    for (mut source, mut target) in [(private()?, shared()?), (shared()?, private()?)] {
        println!(
            "Indexed host grant in bytes, {} to {}",
            source.bytes, target.bytes
        );
        source.run.execute_steps(2)?;
        target.run = target.schema.import(&source.bytes()?)?.into_run()?;
        source.run.execute()?;
        target.run.execute()?;
        assert_eq!(target.run.observe(&target.ids)?, [0, 0, 0, 2]);
        assert_eq!(target.bytes()?, source.bytes()?);
    }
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

#[test]
fn a_short_table_cannot_change_membership_or_publish_motion() -> Result<()> {
    let full = size_of::<[FormationCandidate; PAIRS]>();
    assert!(Boundary::row_bytes() < size_of::<[Connection<1>; PAIRS]>() + full);
    let mut fixture = Fixture::with_pool(false, false, 0, full - 1, 0)?;
    let before = fixture.bytes()?;
    for _ in 0..2 {
        assert!(matches!(fixture.run.execute(),
            Err(Error::Execution {completed_steps:0, cause, ..})
                if *cause == Error::ScratchLimit { required:full, limit:full-1 }
        ));
        assert_eq!(fixture.bytes()?, before);
    }
    Ok(())
}

#[cfg(feature = "state")]
#[path = "support/manifest.rs"]
mod resolved;
