//! Simultaneous feasibility is independent of the model's winner selection rule.
use staged_physics::{
    CapacityError::{self, Exceeded},
    Connection,
    ConnectionCapacity::{Incident, Incoming, Outgoing},
    ConnectionId, ConnectionImage,
    math::PairMode::{Directed, Unordered},
};

#[test]
fn distinct_lifetimes_on_one_pair_each_use_a_site() {
    let key = Unordered.pair(1, 0).unwrap();
    let links =
        [31, 32].map(|id| Connection::<1>::new(ConnectionId(id), key, ConnectionImage::Nearest));
    let mut counters = [u64::MAX; 2];
    let sites = Incident(&[2, 1]);
    assert_eq!(
        sites.check(links.map(Connection::pair), &mut counters),
        Err(Exceeded {
            particle: 1,
            limit: 1
        })
    );
    for link in links {
        assert_eq!(sites.check([link.pair()], &mut counters), Ok(()));
    }
}

#[test]
fn the_same_eligible_pairs_can_have_several_feasible_subsets() {
    let [ab, bc, cd] = [0, 1, 2].map(|i| Unordered.pair(i, i + 1).unwrap());
    let sites = Incident(&[1; 4]);
    let mut scratch = [0; 4];
    assert_eq!(sites.check([bc], &mut scratch), Ok(()));
    assert_eq!(sites.check([ab, cd], &mut scratch), Ok(()));
    for order in [[cd, bc, ab], [ab, bc, cd], [bc, ab, cd]] {
        assert_eq!(
            sites.check(order, &mut scratch),
            Err(Exceeded {
                particle: 1,
                limit: 1
            })
        );
    }
}

#[test]
fn all_directed_subsets_match_independent_endpoint_counts() {
    let all = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)];
    let mut scratch = [0; 3];
    for mask in 0..64 {
        let selected: Vec<_> = all
            .into_iter()
            .enumerate()
            .filter_map(|(i, ends)| (mask & (1 << i) != 0).then_some(ends))
            .collect();
        for code in 0..27 {
            let limits: [u64; 3] = [code % 3, (code / 3) % 3, code / 9];
            for rule in [Incident(&limits), Incoming(&limits), Outgoing(&limits)] {
                let expected = limits
                    .iter()
                    .enumerate()
                    .find_map(|(p, &limit)| {
                        let count = selected
                            .iter()
                            .filter(|&&(a, b)| match rule {
                                Incident(_) => a == p || b == p,
                                Incoming(_) => b == p,
                                Outgoing(_) => a == p,
                            })
                            .count();
                        (u64::try_from(count).unwrap() > limit)
                            .then_some(Exceeded { particle: p, limit })
                    })
                    .map_or(Ok(()), Err);
                let keys = selected.iter().map(|&(a, b)| Directed.pair(a, b).unwrap());
                assert_eq!(rule.check(keys.clone(), &mut scratch), expected);
                assert_eq!(rule.check(keys.rev(), &mut scratch), expected);
            }
        }
    }
}

#[test]
fn invalid_inputs_cannot_be_mistaken_for_a_physical_conflict() {
    let mut scratch = [0; 2];
    let bad = Directed.pair(0, 7).unwrap();
    let invalid = Unordered.pair(1, 0).unwrap();
    let full = Directed.pair(0, 1).unwrap();
    let limits = Outgoing(&[0, 0]);
    for order in [[bad, invalid, full], [full, invalid, bad]] {
        assert_eq!(
            limits.check(order, &mut scratch),
            Err(CapacityError::MissingParticle(7))
        );
    }
    assert_eq!(
        limits.check([full, invalid], &mut scratch),
        Err(CapacityError::DirectionRequired)
    );
    assert_eq!(
        Incoming(&[2, 2]).check([invalid], &mut scratch),
        Err(CapacityError::DirectionRequired)
    );
    assert_eq!(
        limits.check([full], &mut [0]),
        Err(CapacityError::WorkspaceSize)
    );
    assert_eq!(limits.check([], &mut scratch), Ok(()));
    assert_eq!(
        Incident(&[u64::MAX; 2]).check([full, full], &mut scratch),
        Ok(())
    );
}

#[cfg(feature = "chain")]
#[test]
fn a_conflicting_proposal_cannot_consume_ids_or_replace_a_survivor() -> staged_physics::Result<()> {
    use staged_physics::compute::{Error, ExecutionContext, Inputs};
    // Three logical rows AB, BC and CD. The proposed mask explicitly describes
    // the entire next set, including any survivors. It carries no priority.
    let pairs = [0, 1, 2].map(|i| Unordered.pair(i, i + 1).unwrap());
    let limits = crate::resolved::manifest().field(staged_physics::compute::Counter, [4])?;
    let proposed = crate::resolved::manifest().field(staged_physics::compute::Flag, [3])?;
    let mut ids = crate::resolved::manifest().field(staged_physics::compute::Counter, [3])?;
    let mut issued = crate::resolved::manifest().field(staged_physics::compute::Counter, [])?;
    let step = crate::resolved::manifest().simultaneous(
        (&mut ids, &mut issued),
        |(mut ids, mut issued)| {
            ids.update_pair_with(
                &mut issued,
                "check proposal",
                (&limits, &proposed),
                move |(old, count), (limits, mask), (next, high)| {
                    let active = pairs
                        .into_iter()
                        .zip(mask)
                        .filter_map(|(key, &keep)| keep.then_some(key));
                    Incident(limits)
                        .check(active, &mut [0; 4])
                        .map_err(|e| match e {
                            Exceeded { .. } => Error::Kernel("connection capacity exceeded"),
                            _ => Error::Kernel("invalid connection declaration"),
                        })?;
                    high[0] = count[0];
                    for (i, &keep) in mask.iter().enumerate() {
                        if keep {
                            next[i] = if old[i] != 0 {
                                old[i]
                            } else {
                                high[0] = high[0]
                                    .checked_add(1)
                                    .ok_or(Error::Kernel("connection IDs exhausted"))?;
                                high[0]
                            };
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
    let mut schema = plan.checkpoint_schema("w04-incident-ab-bc-cd", 1)?;
    schema.field("limits", &limits)?;
    schema.field("proposed", &proposed)?;
    schema.field("ids", &ids)?;
    schema.field("issued", &issued)?;
    let make = |mask: [bool; 3], sites: [u64; 4]| {
        let mut input = Inputs::new();
        input.bind(&limits, sites)?;
        input.bind(&proposed, mask)?;
        input.bind(&ids, [0, 17, 0])?;
        input.bind_shaped(&issued, [], [17])?;
        plan.instantiate(input)
    };
    let mut conflict = make([true, true, false], [1; 4])?;
    let before = schema.export(&conflict.checkpoint()?)?;
    for _ in 0..2 {
        assert!(
            matches!(conflict.execute(), Err(Error::Execution {completed_steps:0,cause,..}) if *cause==Error::Kernel("connection capacity exceeded"))
        );
        assert_eq!(schema.export(&conflict.checkpoint()?)?, before);
    }
    let mut retain = make([true, true, false], [1, 2, 1, 1])?;
    retain.execute()?;
    assert_eq!(retain.observe(&ids)?, [18, 17, 0]);
    let mut replace = make([true, false, true], [1; 4])?;
    replace.execute()?;
    assert_eq!(replace.observe(&ids)?, [18, 0, 19]);
    let bytes = schema.export(&replace.checkpoint()?)?;
    let mut restored = schema.import(&bytes)?.into_run()?;
    restored.execute()?;
    assert_eq!(restored.observe(&ids)?, [18, 0, 19]);
    assert_eq!(restored.observe(&issued)?, [19]);
    Ok(())
}

#[cfg(feature = "state")]
#[path = "support/manifest.rs"]
mod resolved;
