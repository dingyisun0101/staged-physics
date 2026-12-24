//! Storage decisions must not change any physical selection or call a
//! predicate on a batch that does not fit.
use staged_physics::{
    Connection, ConnectionBoundary, ConnectionCapacity, ConnectionId, ConnectionImage,
    ConnectionImpulseError, ConnectionImpulses, ConnectionOrder, ConnectionPairingKey, Force,
    FormationCandidate,
    FormationRule::{MaximumCardinality, Priority},
    FormationSelector, PairedConnection, ParticleError, ParticleForces, ParticleRk4,
    SelectionError,
    math::{DegreeLimits, Pair, PairMatcher, PairMode},
};

#[test]
fn native_table_sizes_are_checked_without_allocating_a_run() {
    let motion = 7 * size_of::<[f64; 3]>();
    let force = 7 * size_of::<[Force; 3]>();
    assert_eq!(ParticleForces::<3>::storage_bytes(7), Ok(force));
    assert_eq!(ParticleRk4::<3>::storage_bytes(7), Ok(5 * motion + force));
    assert_eq!(ConnectionImpulses::<3>::storage_bytes(7), Ok(motion));
    assert_eq!(
        ParticleRk4::<0>::storage_bytes(1),
        Err(ParticleError::Shape)
    );
    assert_eq!(
        ConnectionImpulses::<0>::storage_bytes(1),
        Err(ConnectionImpulseError::Shape)
    );
    // Each individual table fits. The six-table sum does not.
    let many = usize::MAX / 32;
    assert!(ParticleForces::<1>::storage_bytes(many).is_ok());
    assert_eq!(
        ParticleRk4::<1>::storage_bytes(many),
        Err(ParticleError::AllocationFailed)
    );
    let order = 5 * size_of::<usize>();
    let selector = 7 * (size_of::<DegreeLimits>() + size_of::<u64>())
        + 11 * (size_of::<Pair>() + size_of::<FormationCandidate>())
        + PairMatcher::storage_bytes(MaximumCardinality, 7, 11).unwrap();
    assert_eq!(ConnectionOrder::storage_bytes(5), Ok(order));
    assert_eq!(
        FormationSelector::storage_bytes(MaximumCardinality, 7, 11),
        Ok(selector)
    );
    assert_eq!(
        ConnectionBoundary::storage_bytes(MaximumCardinality, 7, 5, 11),
        Ok(order + selector + 5 * (size_of::<Pair>() + size_of::<ConnectionId>()))
    );
    assert_eq!(
        ConnectionBoundary::storage_bytes(Priority, 7, usize::MAX, 0),
        Err(SelectionError::AllocationFailed)
    );
    assert_eq!(
        ConnectionBoundary::storage_bytes(Priority, 7, 0, usize::MAX),
        Err(SelectionError::AllocationFailed)
    );
}

#[test]
fn bounded_tables_reject_excess_demand_before_either_predicate() {
    let pair = PairMode::Unordered.pair(0, 1).unwrap();
    let link = Connection::<1>::new(ConnectionId(1), pair, ConnectionImage::Nearest);
    let paired = PairedConnection {
        link,
        key: ConnectionPairingKey(1),
    };
    let proposal = FormationCandidate {
        pair,
        key: 3,
        priority: 0,
    };
    let full = SelectionError::WorkspaceExceeded;
    let mut order = ConnectionOrder::bounded(1).unwrap();
    assert_eq!(order.by_id(&[link; 2]).unwrap_err(), full);
    assert_eq!(order.paired_by_id(&[paired; 2]).unwrap_err(), full);
    assert_eq!(order.by_id(&[link]).unwrap().iter().next(), Some(&link));
    let mut selector = FormationSelector::bounded(Priority, 2, 1).unwrap();
    assert_eq!(
        selector.select(Priority, &[], &[], &[proposal; 2]),
        Err(full)
    );
    assert_eq!(
        selector.select(MaximumCardinality, &[], &[], &[proposal]),
        Err(full)
    );
    assert_eq!(
        selector.select(Priority, &[], &[], &[proposal]).unwrap(),
        [proposal]
    );
    let mut boundary = ConnectionBoundary::bounded(Priority, 2, 1, 1).unwrap();
    for (rule, n, m) in [
        (Priority, 2, 1),
        (Priority, 1, 2),
        (MaximumCardinality, 1, 1),
    ] {
        assert_eq!(
            boundary
                .resolve(
                    rule,
                    &[],
                    &[link; 2][..n],
                    &[proposal; 2][..m],
                    |_| unreachable!(),
                    |_| unreachable!()
                )
                .unwrap_err(),
            full
        );
        assert_eq!(
            boundary
                .resolve_paired(
                    rule,
                    &[],
                    &[paired; 2][..n],
                    &[proposal; 2][..m],
                    |_| unreachable!(),
                    |_| unreachable!()
                )
                .unwrap_err(),
            full
        );
    }
    let limits = [ConnectionCapacity::Incident(&[1, 1])];
    let links = [paired];
    let changes = boundary
        .resolve_paired(Priority, &limits, &links, &[proposal], |_| true, |_| true)
        .unwrap();
    assert_eq!(changes.breakages(), [link.id()]);
    assert_eq!(changes.formations(), [proposal]);
}

#[test]
fn reused_index_rechecks_lifetimes_and_pairing_before_breakage() {
    let rows = |ids: [u64; 4]| {
        std::array::from_fn::<_, 4, _>(|i| {
            let pair = PairMode::Unordered.pair(i, 4).unwrap();
            Connection::<1>::new(ConnectionId(ids[i]), pair, ConnectionImage::Nearest)
        })
    };
    let mut work = ConnectionBoundary::bounded(Priority, 5, 4, 0).unwrap();
    let retire = |_: &Connection<1>| true;
    let initial = rows([30, 10, 40, 20]);
    let changed = rows([5, 40, 20, 30]);
    for live in [&initial, &initial, &changed] {
        let changes = work
            .resolve(Priority, &[], live, &[], retire, |_| unreachable!())
            .unwrap();
        let mut expected = live.map(|link| link.id());
        expected.sort_unstable();
        assert_eq!(changes.breakages(), expected);
    }

    // Diagnose the smallest duplicate, even when another duplicate appears
    // first in the previous permutation. No trial may run on invalid input.
    let duplicates = rows([8, 2, 8, 2]);
    let error = work.resolve(Priority, &[], &duplicates, &[], |_| panic!(), |_| panic!());
    assert_eq!(
        error.unwrap_err(),
        SelectionError::DuplicateId(ConnectionId(2))
    );
    let paired = initial.map(|link| PairedConnection {
        link,
        key: ConnectionPairingKey(link.id().0 % 20),
    });
    let error = work.resolve_paired(Priority, &[], &paired, &[], |_| panic!(), |_| panic!());
    assert_eq!(
        error.unwrap_err(),
        SelectionError::DuplicatePairingKey(ConnectionPairingKey(0))
    );

    // Reuse after either failure and after resizing must use current rows.
    for live in [&initial[..], &changed[..1], &[][..], &changed[..]] {
        let changes = work
            .resolve(
                Priority,
                &[],
                live,
                &[],
                |row| row.pair().endpoints()[0] == 0,
                |_| panic!(),
            )
            .unwrap();
        assert_eq!(
            changes.breakages(),
            live.first().map(|row| row.id()).as_slice()
        );
    }
}

#[test]
fn bounded_and_growing_selection_match_as_occupancy_changes() {
    let candidates = [(1, 2, 0), (0, 1, 1), (2, 3, 2)].map(|(a, b, key)| FormationCandidate {
        pair: PairMode::Unordered.pair(a, b).unwrap(),
        priority: 0,
        key,
    });
    let live = [Connection::<1>::new(
        ConnectionId(4),
        candidates[0].pair,
        ConnectionImage::Nearest,
    )];
    let mut growing = ConnectionBoundary::new(4).unwrap();
    let mut fixed = ConnectionBoundary::bounded(MaximumCardinality, 4, 1, 3).unwrap();
    let limits = [ConnectionCapacity::Incident(&[1; 4])];
    for count in [3, 0, 1, 2, 3] {
        for rule in [MaximumCardinality, Priority] {
            for retire in [false, true] {
                let next = &candidates[..count];
                let expected = growing
                    .resolve(rule, &limits, &live, next, |_| retire, |_| true)
                    .unwrap();
                let got = fixed
                    .resolve(rule, &limits, &live, next, |_| retire, |_| true)
                    .unwrap();
                assert_eq!(got, expected);
            }
        }
    }
}
