//! Diverging ID histories under one shared experiment. Each run owns the
//! local IDs, pairing keys, issuance state and logical boundary in its archive.
#![cfg(feature = "chain")]

use staged_physics::{
    Connection, ConnectionBoundary, ConnectionEvents, ConnectionId, ConnectionImage,
    ConnectionPairingKey, ConnectionProbability, FormationCandidate, FormationRule,
    PairedConnection,
    compute::{CheckpointSchema, Error, ExecutionContext, Field, Inputs, Result, Run},
    math::{
        PairMode,
        random::{ExperimentRng, Stream},
    },
};

fn experiment() -> ExperimentRng {
    ExperimentRng::splitmix64_v1(
        71,
        [
            Stream::paired("A", 0, "test"),
            Stream::paired("B", 0, "test"),
        ],
        ConnectionEvents::default().purposes(),
    )
    .unwrap()
}

// Fixed rows AB and CD, each holding (ID, key). ID zero denotes an empty row.
// Only case B forms CD. AB undergoes two corresponding lifetimes in both cases.
struct Fixture {
    run: Run,
    schema: CheckpointSchema,
    links: Field<u64>,
    issued: Field<u64>,
}

impl Fixture {
    fn new(registry: &ExperimentRng, case: &str, reverse: bool) -> Result<Self> {
        let stream = ConnectionEvents::default()
            .bind_paired(registry, case, 0)
            .unwrap();
        let off = ConnectionProbability::new(0.5).unwrap();
        let extra = case == "B";
        let pairs = [(0, 1), (2, 3)].map(|(a, b)| PairMode::Unordered.pair(a, b).unwrap());
        let mut boundary =
            crate::resolved::manifest().field(staged_physics::compute::Counter, [])?;
        let mut links =
            crate::resolved::manifest().field(staged_physics::compute::Counter, [2, 2])?;
        let mut issued = crate::resolved::manifest().field(staged_physics::compute::Counter, [])?;
        let transition = crate::resolved::manifest().simultaneous(
            (&mut boundary, &mut links, &mut issued),
            |(mut boundary, mut links, mut issued)| {
                boundary.update("advance boundary", |old, next| {
                    next[0] = old[0].checked_add(1).ok_or(Error::StepOverflow)?;
                    Ok(())
                })?;
                links.update_pair_with(
                    &mut issued,
                    "advance paired lifetimes",
                    boundary.read(),
                    move |(old, high), step, (next, count)| {
                        let mut active = Vec::new();
                        for (row, pair) in old.as_chunks::<2>().0.iter().zip(pairs) {
                            if row[0] != 0 {
                                active.push(PairedConnection {
                                    link: Connection::<1>::new(
                                        ConnectionId(row[0]),
                                        pair,
                                        ConnectionImage::Nearest,
                                    ),
                                    key: ConnectionPairingKey(row[1]),
                                });
                            }
                        }
                        if reverse {
                            active.reverse();
                        }
                        // Proposal 101 recurs. It requires a fresh correspondence
                        // key when AB reforms at boundary 13.
                        let formation = match step[0] {
                            10 if extra => Some((1, 7)),
                            11 => Some((0, 9)),
                            13 => Some((0, 10)),
                            _ => None,
                        };
                        let event = formation.map(|(i, _)| FormationCandidate {
                            key: [101, 102][i],
                            pair: pairs[i],
                            priority: 0,
                        });
                        let draws = stream.at(step[0]);
                        let mut work = ConnectionBoundary::new(4)
                            .map_err(|_| Error::Kernel("connection scratch"))?;
                        let changes = work
                            .resolve_paired(
                                FormationRule::Priority,
                                &[],
                                &active,
                                event.as_slice(),
                                |row| matches!(step[0], 12 | 14) && draws.breakage(row.key, off),
                                |_| true,
                            )
                            .map_err(|_| Error::Kernel("pairing conflict"))?;
                        next.copy_from_slice(old);
                        for row in next.as_chunks_mut::<2>().0 {
                            if changes.breakages().contains(&ConnectionId(row[0])) {
                                row.fill(0);
                            }
                        }
                        count[0] = high[0];
                        for winner in changes.formations() {
                            let (i, key) = formation.unwrap();
                            assert_eq!(winner.pair, pairs[i]);
                            count[0] = count[0]
                                .checked_add(1)
                                .ok_or(Error::Kernel("ID exhaustion"))?;
                            next[2 * i..2 * i + 2].copy_from_slice(&[count[0], key]);
                        }
                        Ok(())
                    },
                )
            },
        )?;
        let plan = crate::resolved::manifest()
            .program()
            .transition(transition)
            .prepare(&ExecutionContext::declare())?;
        // The paired cases share a seed, but have different model inputs.
        let model = format!(
            "w04-test-{case}-{}",
            registry.resolved_seed(case, 0).unwrap()
        );
        let mut schema = plan.checkpoint_schema(&model, 1)?;
        schema.field("boundary", &boundary)?;
        schema.field("id_and_pairing_key", &links)?;
        schema.field("issued", &issued)?;
        let mut input = Inputs::new();
        input.bind_shaped(&boundary, [], [10])?;
        input.bind_shaped(&links, [2, 2], [0; 4])?;
        input.bind_shaped(&issued, [], [17])?;
        Ok(Self {
            run: plan.instantiate(input)?,
            schema,
            links,
            issued,
        })
    }

    fn archive(&self) -> Result<Vec<u8>> {
        self.schema.export(&self.run.checkpoint()?)
    }
}

#[test]
fn breakage_tracks_the_shared_lifetime_across_divergence_restart_and_reformation() -> Result<()> {
    let registry = experiment();
    let record = registry.record();
    let restored = ExperimentRng::restore(&record).unwrap();
    // Cutoff 2^63 in the separate Python reference. Key 9 breaks at 12.
    // At 14 key 10 breaks while the retired key 9 would have survived.
    for (case, expected, issued) in [
        (
            "A",
            [
                [0, 0, 0, 0],
                [18, 9, 0, 0],
                [0, 0, 0, 0],
                [19, 10, 0, 0],
                [0, 0, 0, 0],
            ],
            19,
        ),
        (
            "B",
            [
                [0, 0, 18, 7],
                [19, 9, 18, 7],
                [0, 0, 18, 7],
                [20, 10, 18, 7],
                [0, 0, 18, 7],
            ],
            20,
        ),
    ] {
        let mut batch = Fixture::new(&registry, case, false)?;
        batch.run.execute_steps(5)?;
        let mut original = Fixture::new(&registry, case, false)?;
        let mut replay = Fixture::new(&restored, case, true)?;
        for (i, rows) in expected.into_iter().enumerate() {
            if i == 2 || i == 4 {
                let bytes = original.archive()?;
                replay = Fixture::new(&restored, case, true)?;
                replay.run = replay.schema.import(&bytes)?.into_run()?;
                let other = if case == "A" { "B" } else { "A" };
                assert!(
                    Fixture::new(&restored, other, true)?
                        .schema
                        .import(&bytes)
                        .is_err()
                );
            }
            original.run.execute()?;
            replay.run.execute()?;
            assert_eq!(
                original.run.observe(&original.links)?,
                rows,
                "{case} at check {i}"
            );
            assert_eq!(original.archive()?, replay.archive()?);
        }
        assert_eq!(original.run.observe(&original.issued)?, [issued]);
        assert_eq!(batch.archive()?, replay.archive()?);
    }
    Ok(())
}

#[cfg(feature = "state")]
#[path = "support/manifest.rs"]
mod resolved;
