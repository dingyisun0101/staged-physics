//! Boundary laws, indexed event identity and registered sampling contracts.
use staged_physics::{
    CapacityError, Connection, ConnectionBoundary, ConnectionCapacity, ConnectionEvents,
    ConnectionId, ConnectionImage, ConnectionPairingKey, ConnectionProbability, FormationCandidate,
    FormationRule::{MaximumCardinality, Priority},
    InvalidProbability, PairedConnection, SelectionError,
    math::{
        PairMode,
        random::{ExperimentRng, Purpose, RandomError, Stream},
    },
};

fn event(key: u64, a: usize, b: usize) -> FormationCandidate {
    FormationCandidate {
        key,
        pair: PairMode::Unordered.pair(a, b).unwrap(),
        priority: 0,
    }
}

fn link(id: u64, a: usize, b: usize) -> Connection<1> {
    Connection::new(
        ConnectionId(id),
        event(0, a, b).pair,
        ConnectionImage::Nearest,
    )
}

fn probability(p: f64) -> ConnectionProbability {
    ConnectionProbability::new(p).unwrap()
}

fn experiment() -> ExperimentRng {
    ExperimentRng::splitmix64_v1(
        71,
        [
            Stream::independent("chain", 0),
            Stream::paired("A", 0, "test"),
            Stream::paired("B", 0, "test"),
        ],
        ConnectionEvents::default().purposes(),
    )
    .unwrap()
}

#[test]
fn invalid_probabilities_fail_and_both_endpoints_are_exact() {
    for p in [
        f64::NAN,
        f64::NEG_INFINITY,
        f64::INFINITY,
        -f64::from_bits(1),
        1.0_f64.next_up(),
    ] {
        assert_eq!(ConnectionProbability::new(p), Err(InvalidProbability));
    }
    let stream = ConnectionEvents::default()
        .bind(&experiment(), "chain", 0)
        .unwrap();
    for i in [0, 17, u64::MAX] {
        let draws = stream.at(i);
        for (p, expected) in [(-0.0, false), (0.0, false), (1.0, true)] {
            assert_eq!(draws.formation(&event(i, 0, 1), probability(p)), expected);
            assert_eq!(draws.breakage(ConnectionId(i), probability(p)), expected);
        }
    }
}

#[test]
fn independent_reference_bits_fix_both_sides_of_the_strict_comparison() {
    // Independent integer reference for seed 71, boundary 12, item 9,
    // component 0 and draw 0. Equality must fail and the next f64 must pass.
    let record = experiment().record();
    let restored = ExperimentRng::restore(&record).unwrap();
    let events = ConnectionEvents::default();
    let independent = events.bind(&restored, "chain", 0).unwrap().at(12);
    for delta in [0, 1] {
        let p = |bits: u64| probability(f64::from_bits(bits + delta));
        assert_eq!(
            independent.formation(&event(9, 0, 1), p(0x3fda_d96a_b2ae_06ce)),
            delta == 1
        );
        assert_eq!(
            independent.breakage(ConnectionId(9), p(0x3f97_1c71_5375_7c00)),
            delta == 1
        );
        for case in ["A", "B"] {
            let paired = events.bind_paired(&restored, case, 0).unwrap().at(12);
            assert_eq!(
                paired.formation(&event(9, 0, 1), p(0x3fe3_a66a_3c68_cd3f)),
                delta == 1
            );
            assert_eq!(
                paired.breakage(ConnectionPairingKey(9), p(0x3fd5_ecdd_7032_a56a)),
                delta == 1
            );
        }
    }
}

#[test]
fn binding_checks_both_purposes_and_sampler_recipes_before_execution() {
    let events = ConnectionEvents::default();
    let duplicate = ConnectionEvents {
        breakage: events.formation,
        ..events
    };
    assert!(matches!(
        duplicate.bind_paired(&experiment(), "A", 0),
        Err(RandomError::PurposeCollision)
    ));
    let other = ConnectionEvents {
        formation: "second.formation.v1",
        breakage: "second.breakage.v1",
    };
    assert!(matches!(
        other.bind_paired(&experiment(), "A", 0),
        Err(RandomError::UnknownPurpose)
    ));
    for wrong in [
        Purpose::named(events.breakage).unit_f32(0).purpose(),
        Purpose::named(events.breakage).unit_f64(1).purpose(),
        Purpose::named(events.breakage)
            .standard_normal_f64(staged_physics::math::random::NormalTransform::Host)
            .purpose(),
    ] {
        let altered = ExperimentRng::splitmix64_v1(
            71,
            [Stream::paired("A", 0, "test")],
            [events.purposes()[0], wrong],
        )
        .unwrap();
        assert!(matches!(
            events.bind_paired(&altered, "A", 0),
            Err(RandomError::IncompatibleSampler)
        ));
    }
}

#[test]
fn deterministic_conditions_release_sites_before_competition_without_a_stream() {
    let active = [link(17, 1, 2), link(3, 1, 2)];
    let mut candidates = [event(9, 1, 2), event(7, 0, 1), event(8, 2, 3)];
    candidates[0].priority = 10;
    let mut boundary = ConnectionBoundary::new(4).unwrap();
    for rule in [Priority, MaximumCardinality] {
        let changes = boundary
            .resolve(
                rule,
                &[ConnectionCapacity::Incident(&[1; 4])],
                &active,
                &candidates,
                |c| c.id().0 < 20,
                |c| c.priority < 10,
            )
            .unwrap();
        assert_eq!(changes.breakages(), &[ConnectionId(3), ConnectionId(17)]);
        assert_eq!(changes.formations(), &candidates[1..]);
    }
}

#[test]
fn repeated_endpoints_use_distinct_event_and_lifetime_coordinates() {
    let draws = ConnectionEvents::default()
        .bind(&experiment(), "chain", 0)
        .unwrap()
        .at(12);
    let mut boundary = ConnectionBoundary::new(2).unwrap();
    let mut active = [link(9, 0, 1), link(17, 0, 1)];
    let mut proposals = [event(7, 0, 1), event(8, 0, 1)];
    for _ in 0..2 {
        let changes = boundary
            .resolve(
                Priority,
                &[ConnectionCapacity::Incident(&[2; 2])],
                &active,
                &proposals,
                |c| draws.breakage(c.id(), probability(0.5)),
                |c| draws.formation(c, probability(0.5)),
            )
            .unwrap();
        assert_eq!(changes.breakages(), &[ConnectionId(9)]);
        assert_eq!(changes.formations(), &[event(8, 0, 1)]);
        active.reverse();
        proposals.reverse();
    }
}

#[test]
fn filtering_cannot_hide_bad_keys_or_invalid_endpoints() {
    let mut boundary = ConnectionBoundary::new(3).unwrap();
    let mut resolve = |active: &[Connection<1>], proposals: &[FormationCandidate]| {
        boundary
            .resolve(Priority, &[], active, proposals, |_| true, |_| false)
            .map(|_| ())
    };
    assert_eq!(
        resolve(&[link(3, 0, 1), link(3, 0, 2)], &[]),
        Err(SelectionError::DuplicateId(ConnectionId(3)))
    );
    assert_eq!(
        resolve(&[], &[event(4, 0, 1), event(4, 0, 2)]),
        Err(SelectionError::DuplicateKey(4))
    );
    let missing = Err(SelectionError::Capacity(CapacityError::MissingParticle(3)));
    assert_eq!(resolve(&[link(4, 1, 3)], &[]), missing);
    assert_eq!(resolve(&[], &[event(4, 1, 3)]), missing);
    assert_eq!(resolve(&[], &[]), Ok(()));
}

#[test]
fn the_binding_must_match_the_declared_sharing_policy() {
    let events = ConnectionEvents::default();
    let registry = experiment();
    assert!(matches!(
        events.bind(&registry, "A", 0),
        Err(RandomError::InconsistentPairing)
    ));
    assert!(matches!(
        events.bind_paired(&registry, "chain", 0),
        Err(RandomError::InconsistentPairing)
    ));
    assert!(matches!(
        events.bind_paired(&registry, "A", 1),
        Err(RandomError::UnknownStream)
    ));
}

#[test]
fn paired_keys_control_trials_but_only_local_ids_can_release_sites() {
    let mut boundary = ConnectionBoundary::new(3).unwrap();
    let registry = experiment();
    // Local 18 is the corresponding AB in case A but an unrelated AB in B.
    let a = PairedConnection {
        link: link(18, 0, 1),
        key: ConnectionPairingKey(9),
    };
    let b = PairedConnection {
        link: link(19, 0, 1),
        key: a.key,
    };
    let extra = PairedConnection {
        link: a.link,
        key: ConnectionPairingKey(7),
    };
    let candidate = event(10, 1, 2);
    for (case, active, local) in [
        ("A", vec![a], 18),
        ("B", vec![extra, b], 19),
        ("B", vec![b, extra], 19),
    ] {
        let draws = ConnectionEvents::default()
            .bind_paired(&registry, case, 0)
            .unwrap()
            .at(12);
        let sites = if case == "A" { 1 } else { 2 };
        let changes = boundary
            .resolve_paired(
                MaximumCardinality,
                &[ConnectionCapacity::Incident(&[sites, sites, 1])],
                &active,
                &[candidate],
                |row| draws.breakage(row.key, probability(0.5)),
                |_| true,
            )
            .unwrap();
        assert_eq!(changes.breakages(), &[ConnectionId(local)]);
        assert_eq!(changes.formations(), &[candidate]);
    }
}

#[test]
fn duplicate_ids_and_duplicate_pairing_keys_are_distinct_errors_before_sampling() {
    let mut boundary = ConnectionBoundary::new(3).unwrap();
    let first = PairedConnection {
        link: link(7, 0, 1),
        key: ConnectionPairingKey(0),
    };
    let second = PairedConnection {
        link: link(8, 1, 2),
        key: ConnectionPairingKey(u64::MAX),
    };
    for (row, error) in [
        (
            PairedConnection {
                key: first.key,
                ..second
            },
            SelectionError::DuplicatePairingKey(first.key),
        ),
        (
            PairedConnection {
                link: first.link,
                ..second
            },
            SelectionError::DuplicateId(first.link.id()),
        ),
    ] {
        for active in [[first, row], [row, first]] {
            assert_eq!(
                boundary.resolve_paired(
                    Priority,
                    &[],
                    &active,
                    &[],
                    |_| panic!("invalid trials reached the sampler"),
                    |_| false
                ),
                Err(error)
            );
        }
    }
    let active = [second, first];
    let result = boundary
        .resolve_paired(Priority, &[], &active, &[], |_| true, |_| false)
        .unwrap();
    assert_eq!(result.breakages(), &[ConnectionId(7), ConnectionId(8)]);
}
