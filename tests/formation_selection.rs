//! Physical ranking, shared sites, surviving lifetimes and replay.
use staged_physics::{
    CapacityError,
    ConnectionCapacity::{Incident, Incoming, Outgoing},
    FormationCandidate,
    FormationRule::{MaximumCardinality, Priority},
    FormationSelector, SelectionError,
    math::{
        Pair,
        PairMode::{Directed, Unordered},
    },
};

fn candidate(key: u64, pair: Pair, priority: i64) -> FormationCandidate {
    FormationCandidate {
        key,
        pair,
        priority,
    }
}

fn path() -> [FormationCandidate; 3] {
    let [ab, bc, cd] = [0, 1, 2].map(|i| Unordered.pair(i, i + 1).unwrap());
    [
        candidate(7, ab, 0),
        candidate(9, bc, 10),
        candidate(8, cd, 0),
    ]
}

#[test]
fn the_model_selects_the_objective_independently_of_discovery_order() {
    let mut workspace = FormationSelector::new(4).unwrap();
    let [ab, bc, cd] = path();
    let limits = [Incident(&[1; 4])];
    for proposals in [
        [ab, bc, cd],
        [ab, cd, bc],
        [bc, ab, cd],
        [bc, cd, ab],
        [cd, ab, bc],
        [cd, bc, ab],
    ] {
        assert_eq!(
            workspace
                .select(Priority, &limits, &[], &proposals)
                .unwrap(),
            &[bc]
        );
        assert_eq!(
            workspace
                .select(MaximumCardinality, &limits, &[], &proposals)
                .unwrap(),
            &[ab, cd]
        );
        for rule in [Priority, MaximumCardinality] {
            assert!(
                workspace
                    .select(rule, &limits, &[bc.pair], &proposals)
                    .unwrap()
                    .is_empty()
            );
            assert_eq!(
                workspace.select(rule, &[], &[], &proposals).unwrap(),
                &[bc, ab, cd]
            );
        }
    }
}

#[test]
fn equal_cardinality_prefers_the_first_event_even_against_a_larger_sum() {
    let mut workspace = FormationSelector::new(4).unwrap();
    let [mut ab, bc, mut cd] = path();
    ab.priority = 9;
    cd.priority = 9;
    let da = candidate(0, Unordered.pair(3, 0).unwrap(), i64::MIN);
    for rule in [Priority, MaximumCardinality] {
        let sites = [Incident(&[1; 4])];
        assert_eq!(
            workspace
                .select(rule, &sites, &[], &[cd, ab, da, bc])
                .unwrap(),
            &[bc, da]
        );
        let tied = [bc, da, cd, ab].map(|c| FormationCandidate {
            priority: i64::MAX,
            ..c
        });
        assert_eq!(
            workspace.select(rule, &sites, &[], &tied).unwrap(),
            &[tied[1], tied[0]]
        );
    }
}

#[test]
fn multiple_lifetimes_intersect_role_limits_after_reserving_survivors() {
    let mut workspace = FormationSelector::new(3).unwrap();
    let ab = Directed.pair(0, 1).unwrap();
    let ba = Directed.pair(1, 0).unwrap();
    let cb = Directed.pair(2, 1).unwrap();
    let ac = Directed.pair(0, 2).unwrap();
    let events = [
        candidate(1, ab, 5),
        candidate(2, ba, 4),
        candidate(3, cb, 3),
        candidate(4, ac, 2),
    ];
    let limits = [
        Incident(&[4, 4, 2]),
        Incoming(&[1, 2, 1]),
        Outgoing(&[2, 1, 1]),
        Incident(&[3, 3, 2]),
    ];
    let mut reversed = limits;
    reversed.reverse();
    for capacities in [limits, reversed] {
        assert_eq!(
            workspace
                .select(Priority, &capacities, &[ab], &events)
                .unwrap(),
            &events[..2]
        );
        assert_eq!(
            workspace
                .select(MaximumCardinality, &capacities, &[ab], &events)
                .unwrap(),
            &events[1..]
        );
        for rule in [Priority, MaximumCardinality] {
            assert_eq!(
                workspace
                    .select(rule, &capacities, &[ab, ab], &events)
                    .unwrap(),
                &events[1..2]
            );
            let copies = [
                candidate(9, ab, 0),
                candidate(6, ab, 0),
                candidate(8, ab, 0),
            ];
            assert_eq!(
                workspace.select(rule, &capacities, &[], &copies).unwrap(),
                &copies[1..]
            );
        }
    }
}

#[test]
fn malformed_inputs_are_errors_even_if_no_new_formation_would_fit() {
    use SelectionError::{Capacity, DuplicateKey};
    let [ab, bc, cd] = path();
    let mut workspace = FormationSelector::new(4).unwrap();
    for rule in [Priority, MaximumCardinality] {
        let full = [Incident(&[0; 4])];
        let duplicate = FormationCandidate { key: ab.key, ..bc };
        assert_eq!(
            workspace.select(rule, &full, &[], &[duplicate, cd, ab]),
            Err(DuplicateKey(ab.key))
        );
        assert_eq!(
            workspace.select(rule, &full, &[bc.pair], &[]),
            Err(Capacity(CapacityError::Exceeded {
                particle: 1,
                limit: 0
            }))
        );
        assert_eq!(
            workspace.select(rule, &[Outgoing(&[0; 4])], &[], &[ab]),
            Err(Capacity(CapacityError::DirectionRequired))
        );
        assert_eq!(
            workspace.select(rule, &[Incoming(&[1; 4])], &[ab.pair], &[]),
            Err(Capacity(CapacityError::DirectionRequired))
        );
        assert_eq!(
            workspace.select(rule, &[Incident(&[1; 3])], &[], &[]),
            Err(Capacity(CapacityError::WorkspaceSize))
        );
        let unknown = Directed.pair(0, 4).unwrap();
        assert_eq!(
            workspace.select(rule, &[], &[unknown], &[]),
            Err(Capacity(CapacityError::MissingParticle(4)))
        );
        assert_eq!(
            workspace.select(rule, &full, &[], &[ab, candidate(4, unknown, 0)]),
            Err(Capacity(CapacityError::MissingParticle(4)))
        );
        assert_eq!(
            workspace
                .select(rule, &[Incident(&[1; 4])], &[], &[ab])
                .unwrap(),
            &[ab]
        );
    }
    assert!(matches!(
        FormationSelector::new(usize::MAX),
        Err(SelectionError::AllocationFailed)
    ));
}

#[cfg(feature = "chain")]
mod replay {
    use super::*;
    use staged_physics::{
        Connection, ConnectionBoundary, ConnectionEvents, ConnectionId, ConnectionImage,
        ConnectionProbability, FormationRule,
        compute::{CheckpointSchema, Error, ExecutionContext, Field, Inputs, Result, Run},
        math::random::{ExperimentRng, Stream},
    };

    // Fixed rows AB, BC, CD with BC initially active. The deterministic
    // fixture retires BC on the second check. The indexed fixture samples
    // breakage and formation for every boundary, using the same row mapping.
    struct Fixture {
        run: Run,
        schema: CheckpointSchema,
        ids: Field<u64>,
        issued: Field<u64>,
    }

    impl Fixture {
        fn new(rule: FormationRule, reverse: bool, high: u64) -> Result<Self> {
            Self::prepare(rule, reverse, high, 0, None)
        }

        fn prepare(
            rule: FormationRule,
            reverse: bool,
            high: u64,
            first: u64,
            experiment: Option<&ExperimentRng>,
        ) -> Result<Self> {
            let stream =
                experiment.map(|e| ConnectionEvents::default().bind(e, "chain", 0).unwrap());
            let on = ConnectionProbability::new(0.75).unwrap();
            let off = ConnectionProbability::new(0.25).unwrap();
            let mut step =
                crate::resolved::manifest().field(staged_physics::compute::Counter, [])?;
            let mut ids =
                crate::resolved::manifest().field(staged_physics::compute::Counter, [3])?;
            let mut issued =
                crate::resolved::manifest().field(staged_physics::compute::Counter, [])?;
            let ranked_rows = path();
            let mut proposals = ranked_rows;
            if reverse {
                proposals.reverse();
            }
            let transition = crate::resolved::manifest().simultaneous(
                (&mut step, &mut ids, &mut issued),
                |(mut step, mut ids, mut issued)| {
                    step.update("advance", |old, next| {
                        next[0] = old[0].checked_add(1).ok_or(Error::StepOverflow)?;
                        Ok(())
                    })?;
                    ids.update_pair_with(
                        &mut issued,
                        "select formations",
                        step.read(),
                        move |(old, high), step, (next, count)| {
                            let mut active: Vec<_> = ranked_rows
                                .iter()
                                .zip(old)
                                .filter(|&(_, &id)| id != 0)
                                .map(|(c, &id)| {
                                    Connection::<1>::new(
                                        ConnectionId(id),
                                        c.pair,
                                        ConnectionImage::Nearest,
                                    )
                                })
                                .collect();
                            if reverse {
                                active.reverse();
                            }
                            // This small host fixture uses private scratch for each invocation.
                            let mut boundary = ConnectionBoundary::new(4)
                                .map_err(|_| Error::Kernel("formation scratch"))?;
                            let draws = stream.map(|s| s.at(step[0]));
                            let changes = boundary
                                .resolve(
                                    rule,
                                    &[Incident(&[1; 4])],
                                    &active,
                                    &proposals,
                                    |link| match draws {
                                        Some(d) => d.breakage(link.id(), off),
                                        None => step[0] == 1 && link.id() == ConnectionId(17),
                                    },
                                    |event| draws.is_none_or(|d| d.formation(event, on)),
                                )
                                .map_err(|_| Error::Kernel("formation selection"))?;
                            for (id, &prior) in next.iter_mut().zip(old) {
                                *id = if changes.breakages().contains(&ConnectionId(prior)) {
                                    0
                                } else {
                                    prior
                                };
                            }
                            count[0] = high[0];
                            for event in changes.formations() {
                                let row =
                                    ranked_rows.iter().position(|c| c.key == event.key).unwrap();
                                count[0] = count[0]
                                    .checked_add(1)
                                    .ok_or(Error::Kernel("connection IDs exhausted"))?;
                                next[row] = count[0];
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
            let model = match rule {
                Priority => "w04-ab-bc-cd-priority",
                MaximumCardinality => "w04-ab-bc-cd-maximum",
            };
            let identity = match experiment {
                Some(e) => format!(
                    "{model}-indexed-v1-on75-off25-seed{}",
                    e.resolved_seed("chain", 0).unwrap()
                ),
                None => model.to_owned(),
            };
            let mut schema = plan.checkpoint_schema(&identity, 1)?;
            schema.field("step", &step)?;
            schema.field("ids", &ids)?;
            schema.field("issued", &issued)?;
            let mut inputs = Inputs::new();
            inputs.bind_shaped(&step, [], [first])?;
            inputs.bind(&ids, [0, 17, 0])?;
            inputs.bind_shaped(&issued, [], [high])?;
            let run = plan.instantiate(inputs)?;
            Ok(Self {
                run,
                schema,
                ids,
                issued,
            })
        }

        fn bytes(&self) -> Result<Vec<u8>> {
            self.schema.export(&self.run.checkpoint()?)
        }
    }

    #[test]
    fn selection_after_restart_preserves_winners_ids_and_archive_bytes() -> Result<()> {
        for (rule, expected, high) in [
            (Priority, [0, 18, 0], 18),
            (MaximumCardinality, [18, 0, 19], 19),
        ] {
            let mut batch = Fixture::new(rule, false, 17)?;
            batch.run.execute_steps(2)?;
            let mut original = Fixture::new(rule, false, 17)?;
            original.run.execute()?;
            assert_eq!(original.run.observe(&original.ids)?, [0, 17, 0]);
            assert_eq!(original.run.observe(&original.issued)?, [17]);
            let bytes = original.bytes()?;
            let mut resumed = Fixture::new(rule, true, 17)?;
            resumed.run = resumed.schema.import(&bytes)?.into_run()?;
            resumed.run.execute()?;
            assert_eq!(resumed.run.observe(&resumed.ids)?, expected);
            assert_eq!(resumed.run.observe(&resumed.issued)?, [high]);
            assert_eq!(batch.bytes()?, resumed.bytes()?);
            let other = if rule == Priority {
                MaximumCardinality
            } else {
                Priority
            };
            assert!(
                Fixture::new(other, false, 17)?
                    .schema
                    .import(&bytes)
                    .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn failure_on_the_second_winner_does_not_publish_the_first() -> Result<()> {
        let mut fixture = Fixture::new(MaximumCardinality, true, u64::MAX - 1)?;
        fixture.run.execute()?;
        let before = fixture.bytes()?;
        for _ in 0..2 {
            assert!(
                matches!(fixture.run.execute(), Err(Error::Execution { completed_steps: 1, cause, .. })
                if *cause == Error::Kernel("connection IDs exhausted"))
            );
            assert_eq!(fixture.bytes()?, before);
        }
        Ok(())
    }

    fn experiment(seed: u64) -> ExperimentRng {
        ExperimentRng::splitmix64_v1(
            seed,
            [Stream::independent("chain", 0)],
            ConnectionEvents::default().purposes(),
        )
        .unwrap()
    }

    #[test]
    fn indexed_replay_after_storage_permutation_matches_each_boundary_and_batch() -> Result<()> {
        // Separate integer reference using cutoffs 3*2^62 and 2^62,
        // exhaustive enumeration of all eight subsets and a checked ID counter.
        let expected = [
            [0, 17, 0],
            [18, 0, 19],
            [18, 0, 19],
            [0, 20, 0],
            [0, 20, 0],
            [21, 0, 0],
            [21, 0, 22],
            [0, 0, 22],
            [23, 0, 22],
            [23, 0, 22],
            [23, 0, 22],
            [23, 0, 22],
            [23, 0, 24],
            [25, 0, 26],
            [27, 0, 26],
            [27, 0, 26],
        ];
        let original = experiment(71);
        let record = original.record();
        let mut batch = Fixture::prepare(MaximumCardinality, false, 17, 0, Some(&original))?;
        batch.run.execute_steps(16)?;
        let mut single = Fixture::prepare(MaximumCardinality, false, 17, 0, Some(&original))?;
        let mut reversed = Fixture::prepare(MaximumCardinality, true, 17, 0, Some(&original))?;
        for (i, ids) in expected.into_iter().enumerate() {
            if i == 3 {
                let saved = single.bytes()?;
                let restored = ExperimentRng::restore(&record).unwrap();
                reversed = Fixture::prepare(MaximumCardinality, true, 17, 0, Some(&restored))?;
                reversed.run = reversed.schema.import(&saved)?.into_run()?;
                let wrong =
                    Fixture::prepare(MaximumCardinality, true, 17, 0, Some(&experiment(72)))?;
                assert!(wrong.schema.import(&saved).is_err());
            }
            single.run.execute()?;
            reversed.run.execute()?;
            assert_eq!(single.run.observe(&single.ids)?, ids, "boundary {i}");
            assert_eq!(single.bytes()?, reversed.bytes()?);
        }
        assert_eq!(single.run.observe(&single.issued)?, [27]);
        assert_eq!(batch.bytes()?, single.bytes()?);
        Ok(())
    }

    #[test]
    fn retry_reuses_the_boundary_even_after_a_partial_issue_or_exhausted_clock() -> Result<()> {
        let experiment = experiment(71);
        let mut partial =
            Fixture::prepare(MaximumCardinality, true, u64::MAX - 1, 0, Some(&experiment))?;
        partial.run.execute()?;
        let before = partial.bytes()?;
        for _ in 0..2 {
            assert!(matches!(partial.run.execute(),
                Err(Error::Execution { completed_steps: 1, cause, .. })
                if *cause == Error::Kernel("connection IDs exhausted")));
            assert_eq!(partial.bytes()?, before);
        }
        let mut exhausted =
            Fixture::prepare(MaximumCardinality, false, 17, u64::MAX, Some(&experiment))?;
        let before = exhausted.bytes()?;
        assert!(matches!(exhausted.run.execute(),
            Err(Error::Execution { completed_steps: 0, cause, .. }) if *cause == Error::StepOverflow));
        assert_eq!(exhausted.bytes()?, before);
        Ok(())
    }
}

#[cfg(feature = "state")]
#[path = "support/manifest.rs"]
mod resolved;
