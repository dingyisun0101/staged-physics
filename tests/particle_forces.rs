//! Independent whole-particle checks for the native force laws and RK4 stages.

use staged_physics::{
    Connection, ConnectionError, ConnectionId, ConnectionImage, ConnectionOrder,
    ConnectionPairingKey, Force, ForceSum, LinearSpring, Mass, PairForce, PairedConnection,
    ParticleError, ParticleForces, ParticleRk4, Particles, SelectionError, TimeStep,
    math::{CartesianSpace, NeighborError, PairMode, PairWorkspace},
};

#[test]
fn direct_and_indexed_forces_follow_logical_neighbors_across_a_corner() {
    let cell = CartesianSpace::periodic([10.0, 8.0]).unwrap();
    let open = CartesianSpace::open().unwrap();
    let spring = LinearSpring::new(2.0).unwrap();
    let mut work = ParticleForces::new(3).unwrap();
    let mut search = PairWorkspace::new(3).unwrap();
    // At each boundary only one pair can contribute. Use independently
    // enumerated force vectors from the open and periodic geometry check.
    let z = [0.0; 2];
    for (x, expected) in [
        (0.5, [[-2.0, -2.0], [2.0, 2.0], z]),
        (2.5, [[2.0, 2.0], z, [-2.0, -2.0]]),
        (4.5, [[-2.0, 2.0], z, [2.0, -2.0]]),
        (6.5, [z; 3]),
    ] {
        let points = [[x, 0.5], [9.5, 7.5], [3.5, 1.5]];
        let velocities = [z; 3];
        let state = Particles::new(&points, &velocities, &[Mass(1.0); 3]).unwrap();
        assert!(std::ptr::eq(state.positions(), &points[..]));
        for (space, reference) in [
            (cell, expected),
            (open, if x == 0.5 { [z; 3] } else { expected }),
        ] {
            for indexed in [false, true] {
                let totals = work
                    .evaluate(state, 0.0, |sum| {
                        if indexed {
                            sum.indexed_neighbors(
                                &space,
                                1.5,
                                PairMode::Unordered,
                                &mut search,
                                |hit| Ok(spring.pair_force(hit.displacement)),
                            )
                        } else {
                            sum.neighbors(&space, 1.5, PairMode::Unordered, |hit| {
                                Ok(spring.pair_force(hit.displacement))
                            })
                        }
                    })
                    .unwrap();
                assert_eq!(totals, reference.map(|row| row.map(Force)));
            }
        }
    }
}

#[test]
fn a_directed_force_can_act_only_on_the_target() {
    let cell = CartesianSpace::periodic([10.0]).unwrap();
    let points = [[0.0], [9.0]];
    let particles = Particles::new(&points, &[[0.0]; 2], &[Mass(1.0); 2]).unwrap();
    let mut forces = ParticleForces::new(2).unwrap();
    let result = forces
        .evaluate(particles, 0.0, |sum| {
            sum.neighbors(&cell, 1.0, PairMode::Directed, |hit| {
                if hit.pair.endpoints() == [1, 0] {
                    Ok(PairForce {
                        second: [Force(hit.displacement[0])],
                        ..PairForce::NONE
                    })
                } else {
                    Ok(PairForce::NONE)
                }
            })
        })
        .unwrap();
    assert_eq!(result, [[Force(1.0)], [Force(0.0)]]);
}

#[test]
fn repeated_lifetimes_use_their_own_images_and_sum_in_id_order() {
    let cell = CartesianSpace::periodic([10.0]).unwrap();
    let pair = PairMode::Unordered.pair(0, 1).unwrap();
    let first = Connection::continuous(ConnectionId(1), pair, &cell, &[[0.0], [4.0]]).unwrap();
    let second = Connection::new(ConnectionId(2), pair, ConnectionImage::Nearest);
    let last = Connection::new(ConnectionId(3), pair, ConnectionImage::Nearest);
    let particles = Particles::new(&[[0.0], [6.0]], &[[0.0]; 2], &[Mass(1.0); 2]).unwrap();
    let mut order = ConnectionOrder::default();
    let mut forces = ParticleForces::new(2).unwrap();
    let huge = 2.0_f64.powi(54);
    let law = |link: &Connection<1>, [d]: [f64; 1]| {
        let force = match (link.id().0, d) {
            (1, 6.0) => huge,
            (2, -4.0) => -huge,
            (3, -4.0) => 1.0,
            _ => return Err(ParticleError::Law("incorrect image or lifetime")),
        };
        Ok(PairForce::balanced([Force(force)]))
    };
    for links in [
        [first, second, last],
        [last, first, second],
        [second, last, first],
    ] {
        let active = order.by_id(&links).unwrap();
        let result = forces
            .evaluate(particles, 0.0, |sum| sum.connections(&cell, active, law))
            .unwrap();
        assert_eq!(result, [[Force(-1.0)], [Force(1.0)]]);
        let paired = links.map(|link| PairedConnection {
            link,
            key: ConnectionPairingKey(7 - link.id().0),
        });
        let active = order.paired_by_id(&paired).unwrap();
        let result = forces
            .evaluate(particles, 0.0, |sum| sum.connections(&cell, active, law))
            .unwrap();
        assert_eq!(result, [[Force(-1.0)], [Force(1.0)]]);
    }
    assert_eq!(
        order.by_id(&[first, first]).unwrap_err(),
        SelectionError::DuplicateId(ConnectionId(1))
    );
    let duplicate = [first, second].map(|link| PairedConnection {
        link,
        key: ConnectionPairingKey(5),
    });
    assert_eq!(
        order.paired_by_id(&duplicate).unwrap_err(),
        SelectionError::DuplicatePairingKey(ConnectionPairingKey(5))
    );
}

#[test]
fn stages_rebuild_the_neighborhood_and_keep_persistent_springs() {
    // Two masses of 2 give unit reduced mass. The relative coordinate q
    // and speed u follow the independently worked connection timing table.
    let space = CartesianSpace::open().unwrap();
    let pair = PairMode::Unordered.pair(0, 1).unwrap();
    let links = [Connection::new(
        ConnectionId(1),
        pair,
        ConnectionImage::Nearest,
    )];
    let mut order = ConnectionOrder::default();
    let mut index = PairWorkspace::new(2).unwrap();
    let mut stepper = ParticleRk4::new(2).unwrap();
    let spring = LinearSpring::new(3.0).unwrap();
    for (q, u, count, expected_stages, endpoint) in [
        (-2.0, 5.0, 0, [-2.0, 0.5, 0.5, 2.25], (2.5, 4.0)),
        (-2.0, 2.0, 0, [-2.0, -1.0, -1.0, 1.5], (1.0, 4.0)),
        (1.0, 4.0, 1, [1.0, 3.0, 1.5, 0.5], (1.75, -2.0)),
    ] {
        let active = order.by_id(&links[..count]).unwrap();
        let mut x = [[-0.5 * q], [0.5 * q]];
        let mut v = [[-0.5 * u], [0.5 * u]];
        let mut stages = Vec::new();
        let initial = Particles::new(&x, &v, &[Mass(2.0); 2]).unwrap();
        let next = stepper
            .advance(initial, 0.0, TimeStep(1.0), |sum| {
                let p = sum.particles().positions();
                stages.push(p[1][0] - p[0][0]);
                sum.indexed_neighbors(&space, 1.0, PairMode::Unordered, &mut index, |hit| {
                    Ok(spring.pair_force(hit.displacement))
                })?;
                sum.connections(&space, active, |_, dx| Ok(spring.pair_force(dx)))
            })
            .unwrap();
        assert_eq!(stages, expected_stages);
        x.copy_from_slice(next.positions);
        v.copy_from_slice(next.velocities);
        assert_eq!(x, [[-0.5 * endpoint.0], [0.5 * endpoint.0]]);
        assert_eq!(v, [[-0.5 * endpoint.1], [0.5 * endpoint.1]]);
    }
}

#[test]
fn stage_time_and_velocity_drive_the_same_law_as_a_measurement() {
    let state = Particles::new(&[[1.0]], &[[0.0]], &[Mass(2.0)]).unwrap();
    let mut trace = Vec::new();
    // x'' = t - v gives a = (0, 1/2, 1/4, 3/4) at the four stages.
    let mut law = |sum: &mut ForceSum<'_, 1>| {
        let v = sum.particles().velocities()[0][0];
        trace.push((sum.time(), v));
        sum.add(0, [Force(2.0 * (sum.time() - v))])
    };
    let mut observe = ParticleForces::new(1).unwrap();
    assert_eq!(
        observe.evaluate(state, 0.5, &mut law).unwrap(),
        [[Force(1.0)]]
    );
    let mut integrator = ParticleRk4::new(1).unwrap();
    let next = integrator.advance(state, 0.0, TimeStep(1.0), law).unwrap();
    assert_eq!(
        trace,
        [(0.5, 0.0), (0.0, 0.0), (0.5, 0.0), (0.5, 0.25), (1.0, 0.25)]
    );
    assert_eq!(next.positions, [[1.125]]);
    assert_eq!(next.velocities, [[0.375]]);
}

#[test]
fn invalid_inputs_and_failed_laws_cannot_leak_partial_motion() {
    assert!(matches!(
        Particles::<0>::new(&[], &[], &[]),
        Err(ParticleError::Shape)
    ));
    assert!(matches!(
        Particles::<1>::new(&[], &[], &[Mass(1.0)]),
        Err(ParticleError::Shape)
    ));
    for mass in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            Particles::new(&[[0.0]], &[[0.0]], &[Mass(mass)]),
            Err(ParticleError::Mass(0))
        ));
    }
    assert!(matches!(
        Particles::new(&[[0.0]], &[[f64::NAN]], &[Mass(1.0)]),
        Err(ParticleError::Motion(0))
    ));
    assert!(matches!(
        ParticleRk4::<3>::new(usize::MAX),
        Err(ParticleError::AllocationFailed)
    ));
    let space = CartesianSpace::open().unwrap();
    let state = Particles::new(&[[1.0]], &[[2.0]], &[Mass(1.0)]).unwrap();
    let mut totals = ParticleForces::new(1).unwrap();
    let mut scratch = PairWorkspace::new(2).unwrap();
    assert_eq!(
        totals.evaluate(state, 0.0, |sum| sum.indexed_neighbors(
            &space,
            1.0,
            PairMode::Unordered,
            &mut scratch,
            |_| unreachable!()
        )),
        Err(ParticleError::Search(NeighborError::WrongPointCount))
    );
    let links = [Connection::new(
        ConnectionId(1),
        PairMode::Directed.pair(0, 1).unwrap(),
        ConnectionImage::Nearest,
    )];
    let mut order = ConnectionOrder::default();
    let active = order.by_id(&links).unwrap();
    assert_eq!(
        totals.evaluate(state, 0.0, |sum| sum.connections(
            &space,
            active,
            |_, _| unreachable!()
        )),
        Err(ParticleError::Connection(ConnectionError::MissingEndpoint(
            1
        )))
    );
    assert_eq!(
        totals.evaluate(state, 0.0, |sum| {
            sum.add(0, [Force(f64::MAX)])?;
            sum.add(0, [Force(f64::MAX)])
        }),
        Err(ParticleError::Force(0))
    );
    assert_eq!(
        totals.evaluate(state, 0.0, |_| Ok(())).unwrap(),
        [[Force(0.0)]]
    );
    let mut rk = ParticleRk4::new(1).unwrap();
    for (time, step) in [
        (0.0, 0.0),
        (0.0, -1.0),
        (0.0, f64::from_bits(2)),
        (0.0, f64::NAN),
        (f64::MAX, f64::MAX),
        (2.0_f64.powi(53), 1.0),
    ] {
        assert!(matches!(
            rk.advance(state, time, TimeStep(step), |_| unreachable!()),
            Err(ParticleError::Time)
        ));
    }
    let tiny = Particles::new(&[[0.0]], &[[0.0]], &[Mass(f64::MIN_POSITIVE)]).unwrap();
    assert!(matches!(
        rk.advance(tiny, 0.0, TimeStep(1.0), |sum| sum.add(0, [Force(8.0)])),
        Err(ParticleError::Motion(0))
    ));
    for failed_stage in 1..=4 {
        let mut stage = 0;
        let result = rk.advance(state, 0.0, TimeStep(1.0), |sum| {
            stage += 1;
            sum.add(0, [Force(-1.0)])?;
            if stage == failed_stage {
                return Err(ParticleError::Law("rejected"));
            }
            Ok(())
        });
        assert!(matches!(result, Err(ParticleError::Law("rejected"))));
        assert_eq!(stage, failed_stage);
        assert_eq!(state.positions(), [[1.0]]);
        assert_eq!(state.velocities(), [[2.0]]);
        let next = rk.advance(state, 0.0, TimeStep(1.0), |_| Ok(())).unwrap();
        assert_eq!(next.positions, [[3.0]]);
        assert_eq!(next.velocities, [[2.0]]);
    }
}
