//! Accepted events change momentum at fixed positions. Verify the native
//! proposal and its ordered arithmetic independently of a time integrator.
use staged_physics::{
    Connection, ConnectionBoundary,
    ConnectionCapacity::Incident,
    ConnectionEvent::{Breakage, Formation},
    ConnectionId, ConnectionImage, ConnectionImpulseError as Error, ConnectionImpulses,
    ConnectionPairingKey, FormationCandidate,
    FormationRule::{MaximumCardinality, Priority},
    Impulse, Mass, PairImpulse, PairedConnection,
    math::{
        CartesianSpace,
        PairMode::{Directed, Unordered},
    },
};

fn candidate(key: u64, a: usize, b: usize, priority: i64) -> FormationCandidate {
    FormationCandidate {
        key,
        pair: Unordered.pair(a, b).unwrap(),
        priority,
    }
}

fn link(id: u64, a: usize, b: usize) -> Connection<1> {
    Connection::new(
        ConnectionId(id),
        Unordered.pair(a, b).unwrap(),
        ConnectionImage::Nearest,
    )
}

#[test]
fn only_confirmed_events_change_motion_and_all_laws_read_one_velocity_snapshot() {
    let mut boundary = ConnectionBoundary::new(6).unwrap();
    let mut impulses = ConnectionImpulses::new(6).unwrap();
    let active = [link(31, 4, 5), link(17, 1, 2)];
    let proposals = [
        candidate(2, 1, 2, 10),
        candidate(1, 0, 1, 0),
        candidate(3, 2, 3, 0),
        candidate(4, 0, 3, 100),
        candidate(5, 4, 5, 200),
    ];
    let before = [[2.0], [1.0], [0.0], [-1.0], [-0.0], [1.0]];
    let masses = [
        Mass(2.0),
        Mass(1.0),
        Mass(4.0),
        Mass(1.0),
        Mass(1.0),
        Mass(2.0),
    ];
    for rule in [Priority, MaximumCardinality] {
        let changes = boundary
            .resolve(
                rule,
                &[Incident(&[1; 6])],
                &active,
                &proposals,
                |c| c.id() == ConnectionId(17),
                |c| c.key != 4,
            )
            .unwrap();
        let after = impulses
            .velocities(&changes, &masses, &before, |event| {
                let [a, b] = event.pair().endpoints();
                let j = match event {
                    Breakage {
                        link,
                        pairing_key: None,
                    } if link.id() == ConnectionId(17) => 2.0,
                    Formation(c) if changes.formations().contains(c) => before[a][0] - before[b][0],
                    _ => panic!("unexpected impulse"),
                };
                Ok(PairImpulse::balanced([Impulse(j)]))
            })
            .unwrap();
        // BC breaks with (-2,+2). Priority reforms BC with (-1,+1).
        // Maximum cardinality instead forms AB and CD with (-1,+1) each.
        let expected = match rule {
            Priority => [[2.0], [-2.0], [0.75], [-1.0], [-0.0], [1.0]],
            MaximumCardinality => [[1.5], [0.0], [0.25], [0.0], [-0.0], [1.0]],
        };
        assert_eq!(after, &expected);
        assert_eq!(after[4][0].to_bits(), (-0.0_f64).to_bits());
        let momentum = |v: &[[f64; 1]]| v.iter().zip(masses).map(|(v, m)| m.0 * v[0]).sum::<f64>();
        assert_eq!(momentum(after), momentum(&before));
    }
}

#[test]
fn simultaneous_jumps_sum_momentum_before_dividing_and_adding_velocity_once() {
    let mut boundary = ConnectionBoundary::new(2).unwrap();
    let mut work = ConnectionImpulses::new(2).unwrap();
    let mut active = [link(2, 0, 1), link(1, 0, 1)];
    let mut proposals = [
        candidate(8, 0, 1, 0),
        candidate(9, 0, 1, 1),
        candidate(7, 0, 1, 0),
    ];
    let huge = 18_014_398_509_481_984.0;
    for _ in 0..6 {
        let changes = boundary
            .resolve(Priority, &[], &active, &proposals, |_| true, |_| true)
            .unwrap();
        let before = [[3.0], [1.0]];
        let after = work
            .velocities(&changes, &[Mass(2.0), Mass(4.0)], &before, |event| {
                let j = match event {
                    Breakage { link, .. } if link.id() == ConnectionId(1) => huge,
                    Breakage { .. } => -huge,
                    Formation(c) if c.key == 9 => huge,
                    Formation(c) if c.key == 7 => -huge,
                    Formation(_) => 1.0,
                };
                Ok(PairImpulse::balanced([Impulse(j)]))
            })
            .unwrap();
        assert_eq!(after, &[[2.5], [1.25]]);
        active.reverse();
        proposals.rotate_left(1);
    }
}

#[test]
fn directed_laws_see_the_retired_image_and_paired_key_and_can_act_on_one_endpoint() {
    let space = CartesianSpace::periodic([10.0, 10.0]).unwrap();
    let pair = Directed.pair(1, 0).unwrap();
    let active = [PairedConnection {
        link: Connection::continuous(ConnectionId(18), pair, &space, &[[1.0, 1.0], [9.0, 1.0]])
            .unwrap(),
        key: ConnectionPairingKey(9),
    }];
    let mut boundary = ConnectionBoundary::new(2).unwrap();
    let changes = boundary
        .resolve_paired(Priority, &[], &active, &[], |_| true, |_| false)
        .unwrap();
    let mut work = ConnectionImpulses::new(2).unwrap();
    let after = work
        .velocities(
            &changes,
            &[Mass(2.0), Mass(1.0)],
            &[[1.0, 1.0], [2.0, 2.0]],
            |event| {
                let Breakage { link, pairing_key } = event else {
                    panic!()
                };
                assert_eq!(pairing_key, Some(ConnectionPairingKey(9)));
                let delta = link.displacement(&space, &[[5.0, 3.0], [9.0, 1.0]])?;
                assert_eq!(delta, [6.0, 2.0]);
                Ok(PairImpulse {
                    first: [Impulse(0.0); 2],
                    second: delta.map(Impulse),
                })
            },
        )
        .unwrap();
    assert_eq!(after, &[[4.0, 2.0], [2.0, 2.0]]);
}

#[test]
fn a_bad_event_or_failed_motion_discards_scratch_and_allows_a_clean_retry() {
    let mut boundary = ConnectionBoundary::new(2).unwrap();
    let mut work = ConnectionImpulses::new(2).unwrap();
    let active = [link(1, 0, 1), link(2, 0, 1)];
    let changes = boundary
        .resolve(Priority, &[], &active, &[], |_| true, |_| false)
        .unwrap();
    let before = [[0.0], [-0.0]];
    let masses = [Mass(1.0); 2];
    for j in [f64::MAX, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            work.velocities(&changes, &masses, &before, |_| Ok(PairImpulse::balanced([
                Impulse(j)
            ]))),
            Err(Error::NonFiniteImpulse(0))
        ));
    }
    assert_eq!(
        work.velocities(&changes, &masses, &before, |event| match event {
            Breakage { link, .. } if link.id() == ConnectionId(1) =>
                Ok(PairImpulse::balanced([Impulse(1.0)])),
            _ => Err(Error::Law("rejected")),
        }),
        Err(Error::Law("rejected"))
    );
    let none = |_| Ok(PairImpulse::NONE);
    assert_eq!(
        work.velocities(&changes, &masses[..1], &before, none),
        Err(Error::Shape)
    );
    assert!(matches!(
        work.velocities(&changes, &[Mass(1.0), Mass(0.0)], &before, none),
        Err(Error::Motion(1, _))
    ));
    assert!(matches!(
        work.velocities(&changes, &masses, &[[0.0], [f64::NAN]], none),
        Err(Error::Motion(1, _))
    ));
    assert!(matches!(
        work.velocities(&changes, &[Mass(1.0), Mass(0.5)], &before, |_| Ok(
            PairImpulse::balanced([Impulse(f64::MAX / 2.0)])
        )),
        Err(Error::Motion(1, _))
    ));
    let after = work.velocities(&changes, &masses, &before, none).unwrap();
    assert_eq!(after[0][0].to_bits(), 0);
    assert_eq!(after[1][0].to_bits(), (-0.0_f64).to_bits());
    assert!(matches!(ConnectionImpulses::<0>::new(2), Err(Error::Shape)));
    assert!(matches!(
        ConnectionImpulses::<2>::new(usize::MAX),
        Err(Error::AllocationFailed)
    ));
}
