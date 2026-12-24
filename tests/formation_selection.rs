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
        FormationRule,
        compute::{
            CheckpointSchema, Error, ExecutionContext, Field, Inputs, Program, Result, Run,
            Transition,
        },
    };

    // Fixed rows AB, BC, CD. The initial BC survives the first boundary.
    // Retire it at the second boundary, before considering all three proposals.
    struct Fixture {
        run: Run,
        schema: CheckpointSchema,
        ids: Field<u64>,
        issued: Field<u64>,
    }

    impl Fixture {
        fn new(rule: FormationRule, reverse: bool, high: u64) -> Result<Self> {
            let mut step = Field::<u64>::new([])?;
            let mut ids = Field::<u64>::new([3])?;
            let mut issued = Field::<u64>::new([])?;
            let ranked_rows = path();
            let mut proposals = ranked_rows;
            if reverse {
                proposals.reverse();
            }
            let transition = Transition::simultaneous(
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
                            next.copy_from_slice(old);
                            if step[0] == 1 {
                                next[1] = 0;
                            }
                            let survivors: Vec<_> = ranked_rows
                                .iter()
                                .zip(next.iter())
                                .filter_map(|(c, &id)| (id != 0).then_some(c.pair))
                                .collect();
                            // Local scratch isolates the host correctness fixture from
                            // other runs. No mutable workspace is shared by the plan.
                            let mut selector = FormationSelector::new(4)
                                .map_err(|_| Error::Kernel("formation scratch"))?;
                            let winners = selector
                                .select(rule, &[Incident(&[1; 4])], &survivors, &proposals)
                                .map_err(|_| Error::Kernel("formation selection"))?;
                            count[0] = high[0];
                            for event in winners {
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
            let plan = Program::declare()
                .transition(transition)
                .prepare(&ExecutionContext::declare())?;
            let model = match rule {
                Priority => "w04-ab-bc-cd-priority",
                MaximumCardinality => "w04-ab-bc-cd-maximum",
            };
            let mut schema = plan.checkpoint_schema(model, 1)?;
            schema.field("step", &step)?;
            schema.field("ids", &ids)?;
            schema.field("issued", &issued)?;
            let mut inputs = Inputs::new();
            inputs.bind_shaped(&step, [], [0])?;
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
}
