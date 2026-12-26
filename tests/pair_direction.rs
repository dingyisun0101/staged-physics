//! Endpoint direction, independent lifetimes and restart on one physical pair.
use staged_physics::{
    Connection, ConnectionError, ConnectionId, ConnectionImage,
    math::{
        CartesianSpace,
        PairMode::{Directed, Unordered},
        PairWorkspace,
    },
};

#[test]
fn canonical_and_directed_connections_keep_their_own_signed_images() -> Result<(), ConnectionError>
{
    let cell = CartesianSpace::periodic([10.0]).unwrap();
    let points = [[0.5], [9.5]];
    let view = cell.neighbors(&points, 1.0).unwrap();
    let mut work = PairWorkspace::new(2).unwrap();
    let mut matches = view.indexed_pairs(Directed, &mut work).unwrap();
    let forward = matches.next().unwrap();
    let reverse = matches.next().unwrap();
    assert!(matches.next().is_none());
    let a = Connection::continuous(ConnectionId(31), forward.pair, &cell, &points)?;
    let b = Connection::continuous(ConnectionId(32), reverse.pair, &cell, &points)?;
    let c = Connection::continuous(
        ConnectionId(33),
        Unordered.pair(1, 0).unwrap(),
        &cell,
        &points,
    )?;
    assert_eq!(a.image(), ConnectionImage::Continuous([-1]));
    assert_eq!(b.image(), ConnectionImage::Continuous([1]));
    assert_eq!(c.image(), a.image());
    assert_ne!(a.pair(), c.pair());
    let crossing = [[0], [1]];
    let next = [[0.5], [1.5]];
    for (old, expected) in [(a, [1.0]), (b, [-1.0]), (c, [1.0])] {
        let new = old.after_crossings(&cell, &crossing)?;
        assert_eq!((new.id(), new.pair()), (old.id(), old.pair()));
        assert_eq!(new.displacement(&cell, &next)?, expected);
    }
    assert_eq!(
        b.displacement(&cell, &points[..1]),
        Err(ConnectionError::MissingEndpoint(1))
    );
    assert_eq!(
        a.after_crossings(&cell, &[]),
        Err(ConnectionError::MissingEndpoint(0))
    );
    Ok(())
}

#[cfg(feature = "chain")]
mod replay {
    use super::*;
    use staged_physics::compute::{
        CheckpointSchema, Error, ExecutionContext, Field, Inputs, Plan, Result, Run,
    };

    /// Both sources look in the positive direction, with a half-unit rear margin.
    /// Existing links break only when the partner moves behind that margin.
    fn eligible(displacement: [f64; 1]) -> bool {
        displacement[0] >= -0.5
    }

    /// With two particles there is one possible target per source. Zero marks
    /// a vacant row in this fixture. Each formation gets a fresh nonzero ID.
    struct Model {
        plan: Plan,
        schema: CheckpointSchema,
        positions: Field<f64>,
        ids: Field<u64>,
        issued: Field<u64>,
    }

    impl Model {
        fn new() -> Result<Self> {
            let cell = CartesianSpace::periodic([6.0]).unwrap();
            let mut positions = crate::resolved::double().real([2])?;
            let mut ids =
                crate::resolved::manifest().field(staged_physics::compute::Counter, [2])?;
            let mut issued =
                crate::resolved::manifest().field(staged_physics::compute::Counter, [])?;
            let step = crate::resolved::manifest().ordered(
                (&mut positions, &mut ids, &mut issued),
                |(mut x, mut ids, mut issued)| {
                    x.update("move", |x, out| {
                        out.copy_from_slice(&[x[0], x[1] - 1.0]);
                        Ok(())
                    })?;
                    ids.update_pair_with(
                        &mut issued,
                        "directed links",
                        x.read(),
                        move |(old, count), x, (next, high)| {
                            let (points, _) = x.as_chunks::<1>();
                            high[0] = count[0];
                            // Evaluate every existing connection, including those
                            // beyond the formation radius. Both orientations have independent lifetimes.
                            for (source, &id) in old.iter().enumerate() {
                                if id == 0 {
                                    continue;
                                }
                                let key = Directed.pair(source, 1 - source).unwrap();
                                let link = Connection::new(
                                    ConnectionId(id),
                                    key,
                                    ConnectionImage::Nearest,
                                );
                                let d = link
                                    .displacement(&cell, points)
                                    .map_err(|_| Error::Kernel("invalid link"))?;
                                if eligible(d) {
                                    next[source] = link.id().0;
                                }
                            }
                            // A single geometric traversal feeds both directions.
                            let view = cell
                                .neighbors(points, 2.0)
                                .map_err(|_| Error::Kernel("invalid points"))?;
                            for hit in view.pairs(Directed) {
                                let [source, _] = hit.pair.endpoints();
                                if next[source] == 0 && eligible(hit.displacement) {
                                    high[0] = high[0]
                                        .checked_add(1)
                                        .ok_or(Error::Kernel("connection IDs exhausted"))?;
                                    next[source] = high[0];
                                }
                            }
                            Ok(())
                        },
                    )
                },
            )?;
            let plan = crate::resolved::manifest()
                .program()
                .transition(step)
                .prepare(&ExecutionContext::declare())?;
            let mut schema = plan.checkpoint_schema(
                &format!(
                    "w04-directed-nearest-period6-rear0.5-radius2-{}",
                    staged_physics::math::DISTANCE_VERSION
                ),
                2,
            )?;
            schema.field("position", &positions)?;
            schema.field("directed_id_by_source", &ids)?;
            schema.field("issued", &issued)?;
            Ok(Self {
                plan,
                schema,
                positions,
                ids,
                issued,
            })
        }

        fn start(&self) -> Result<Run> {
            let mut inputs = Inputs::new();
            inputs.bind(&self.positions, [0.0, 2.5])?;
            inputs.bind(&self.ids, [0, 0])?;
            inputs.bind_shaped(&self.issued, [], [0])?;
            self.plan.instantiate(inputs)
        }

        fn archive(&self, run: &Run) -> Result<Vec<u8>> {
            self.schema.export(&run.checkpoint()?)
        }
    }

    #[test]
    fn one_direction_can_survive_the_other_and_resume_outside_the_search() -> Result<()> {
        let source = Model::new()?;
        let dest = Model::new()?;
        let mut uninterrupted = source.start()?;
        let mut resumed = dest.start()?;
        for expected in [
            [1, 0],
            [1, 2],
            [1, 2],
            [0, 2],
            [0, 2],
            [0, 0],
            [3, 0],
            [3, 4],
        ] {
            uninterrupted.execute()?;
            resumed.execute()?;
            assert_eq!(uninterrupted.observe(&source.ids)?, expected);
            assert_eq!(resumed.observe(&dest.ids)?, expected);
            let bytes = source.archive(&uninterrupted)?;
            assert_eq!(bytes, dest.archive(&resumed)?);
            if uninterrupted.completed_steps() == 5 {
                assert_eq!(uninterrupted.observe(&source.positions)?, [0.0, -2.5]);
                resumed = dest.schema.import(&bytes)?.into_run()?;
            }
        }
        let mut batch = source.start()?;
        batch.execute_steps(8)?;
        assert_eq!(source.archive(&batch)?, dest.archive(&resumed)?);
        Ok(())
    }
}

#[cfg(feature = "state")]
#[path = "support/manifest.rs"]
mod resolved;
