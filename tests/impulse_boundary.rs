//! Three particles drift, form two links, leave formation range, break and
//! reconnect. All times, positions, impulses and masses are exactly representable.
#![cfg(feature = "chain")]

use staged_physics::{
    Connection, ConnectionBoundary, ConnectionCapacity, ConnectionEvent, ConnectionId,
    ConnectionImage, ConnectionImpulses, FormationCandidate, FormationRule, Impulse, Mass,
    PairImpulse,
    compute::{CheckpointSchema, Error, ExecutionContext, Field, Inputs, Result, Run},
    math::{CartesianSpace, PairMode},
};

struct Fixture {
    run: Run,
    schema: CheckpointSchema,
    x: Field<f64>,
    v: Field<f64>,
    links: Field<u64>,
}

impl Fixture {
    // A one-unit free drift precedes each boundary. Fixed logical rows AB,
    // BC and the last issued ID are sufficient for this path.
    fn new(reverse: bool, issued: u64) -> Result<Self> {
        let mut x = crate::resolved::double().real([3, 1])?;
        let mut v = crate::resolved::double().real([3, 1])?;
        let mut links = crate::resolved::manifest().field(staged_physics::compute::Counter, [3])?;
        let drift = crate::resolved::manifest().ordered(&mut x, |mut x| {
            x.update_with("free flight", &v, |old, v, next| {
                for ((out, &x), &v) in next.iter_mut().zip(old).zip(v) {
                    *out = x + v;
                }
                Ok(())
            })
        })?;
        let space = CartesianSpace::<1>::open().unwrap();
        let pairs = [0, 1].map(|i| PairMode::Unordered.pair(i, i + 1).unwrap());
        let boundary = crate::resolved::manifest().simultaneous(
            (&mut v, &mut links),
            |(mut v, mut links)| {
                v.update_pair_with(
                    &mut links,
                    "connection impulses",
                    &x,
                    move |(v, old), x, (after, next)| {
                        let points = x.as_chunks::<1>().0;
                        let mut active = Vec::new();
                        for (pair, &id) in pairs.into_iter().zip(old) {
                            if id != 0 {
                                active.push(Connection::<1>::new(
                                    ConnectionId(id),
                                    pair,
                                    ConnectionImage::Nearest,
                                ));
                            }
                        }
                        let mut candidates = Vec::new();
                        let near = space
                            .neighbors(points, 1.0)
                            .map_err(|_| Error::Kernel("invalid geometry"))?;
                        for hit in near.pairs(PairMode::Unordered) {
                            if let Some(row) = pairs.iter().position(|&p| p == hit.pair)
                                && old[row] == 0
                            {
                                candidates.push(FormationCandidate {
                                    key: [7, 8][row],
                                    pair: hit.pair,
                                    priority: 0,
                                });
                            }
                        }
                        if reverse {
                            active.reverse();
                            candidates.reverse();
                        }
                        // Local scratch in this small host fixture. Each law sees the
                        // integrated positions and the same pre-impulse velocities.
                        let mut resolver = ConnectionBoundary::new(3).unwrap();
                        let changes = resolver
                            .resolve(
                                FormationRule::Priority,
                                &[ConnectionCapacity::Incident(&[1, 2, 1])],
                                &active,
                                &candidates,
                                |link| link.displacement(&space, points).unwrap()[0].abs() >= 2.0,
                                |_| true,
                            )
                            .map_err(|_| Error::Kernel("connection boundary"))?;
                        let mut jumps = ConnectionImpulses::new(3).unwrap();
                        let proposed = jumps
                            .velocities(&changes, &[Mass(1.0); 3], v.as_chunks::<1>().0, |event| {
                                Ok(PairImpulse::balanced([Impulse(match event {
                                    ConnectionEvent::Formation(_) => 1.0,
                                    ConnectionEvent::Breakage { .. } => -1.0,
                                })]))
                            })
                            .map_err(|_| Error::Kernel("event impulse"))?;
                        after.copy_from_slice(proposed.as_flattened());
                        next.copy_from_slice(old);
                        for id in &mut next[..2] {
                            if changes.breakages().contains(&ConnectionId(*id)) {
                                *id = 0;
                            }
                        }
                        // Failure here must also discard drift and the private jump.
                        for event in changes.formations() {
                            let row = pairs.iter().position(|&p| p == event.pair).unwrap();
                            next[2] = next[2]
                                .checked_add(1)
                                .ok_or(Error::Kernel("ID exhaustion"))?;
                            next[row] = next[2];
                        }
                        Ok(())
                    },
                )
            },
        )?;
        let plan = crate::resolved::manifest()
            .program()
            .transition(drift)
            .transition(boundary)
            .prepare(&ExecutionContext::declare())?;
        let mut schema = plan.checkpoint_schema(
            &format!(
                "w04-path-impulses-{}",
                staged_physics::math::DISTANCE_VERSION
            ),
            2,
        )?;
        schema.field("positions", &x)?;
        schema.field("velocities", &v)?;
        schema.field("lifetimes", &links)?;
        let mut input = Inputs::new();
        input.bind_shaped(&x, [3, 1], [0.0, 1.5, 3.0])?;
        input.bind_shaped(&v, [3, 1], [0.5, 0.0, -0.5])?;
        input.bind(&links, [0, 0, issued])?;
        Ok(Self {
            run: plan.instantiate(input)?,
            schema,
            x,
            v,
            links,
        })
    }

    fn bytes(&self) -> Result<Vec<u8>> {
        self.schema.export(&self.run.checkpoint()?)
    }
}

#[test]
fn simultaneous_events_publish_once_and_restart_outside_search_range() -> Result<()> {
    let mut run = Fixture::new(false, 0)?;
    let mut reversed = Fixture::new(true, 0)?;
    let mut batch = Fixture::new(false, 0)?;
    batch.run.execute_steps(5)?;
    for (i, (x, v, links)) in [
        (0.5, -0.5, [1, 2, 2]),
        (0.0, -0.5, [1, 2, 2]),
        (-0.5, 0.5, [0, 0, 2]),
        (0.0, 0.5, [0, 0, 2]),
        (0.5, -0.5, [3, 4, 4]),
    ]
    .into_iter()
    .enumerate()
    {
        if i == 2 {
            reversed = Fixture::new(true, 0)?;
            reversed.run = reversed.schema.import(&run.bytes()?)?.into_run()?;
        }
        run.run.execute()?;
        reversed.run.execute()?;
        assert_eq!(run.run.observe(&run.x)?, [x, 1.5, 3.0 - x]);
        assert_eq!(run.run.observe(&run.v)?, [v, 0.0, -v]);
        assert_eq!(run.run.observe(&run.links)?, links);
        assert_eq!(run.bytes()?, reversed.bytes()?);
    }
    assert_eq!(batch.bytes()?, run.bytes()?);
    Ok(())
}

#[test]
fn failed_second_formation_rolls_back_positions_velocities_and_ids() -> Result<()> {
    let mut model = Fixture::new(true, u64::MAX - 1)?;
    let before = model.bytes()?;
    for _ in 0..2 {
        assert!(
            matches!(model.run.execute(),Err(Error::Execution{completed_steps:0,cause,..})
            if *cause==Error::Kernel("ID exhaustion"))
        );
        assert_eq!(model.bytes()?, before);
    }
    Ok(())
}

#[cfg(feature = "state")]
#[path = "support/manifest.rs"]
mod resolved;
