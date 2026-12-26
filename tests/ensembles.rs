//! Independent particle checks for the native operations.
use staged_physics::{
    math::{CartesianSpace, PairWorkspace, random::IndexedRng},
    *,
};
#[test]
fn unordered_periodic_pairs_give_consistent_moments() {
    let space = CartesianSpace::periodic([8., 8.]).unwrap();
    let mut workspace = PairWorkspace::new(3).unwrap();
    let mut force = [[1.; 2]; 3];
    let totals = radial_sum(
        &space,
        &[[0., 0.], [7., 0.], [4., 4.]],
        2.,
        &mut workspace,
        &mut force,
        |r| Ok((r * r, -2. * r)),
    )
    .unwrap();
    assert_eq!((totals.potential, totals.virial), (1., -2.));
    assert_eq!(force, [[-2., 0.], [2., 0.], [0., 0.]]);
    assert!(
        radial_sum(
            &space,
            &[[0., 0.]; 3],
            2.,
            &mut workspace,
            &mut force,
            |_| Ok((0., 0.))
        )
        .is_err()
    );
}
#[test]
fn batched_bath_preserves_global_draws() {
    let bath = LangevinBath::new(FrictionRate(1.), ThermalEnergy(1.))
        .unwrap()
        .velocity_step(Mass(1.), TimeStep(0.1))
        .unwrap();
    let rng = IndexedRng::splitmix64_v1(42).at(5, 3);
    let v = [1., -2., 3., 4.];
    let mut out = [0.; 4];
    bath.apply_indexed(&v[..1], &mut out[..1], rng, 6, 2)
        .unwrap();
    bath.apply_indexed(&v[1..], &mut out[1..], rng, 7, 2)
        .unwrap();
    for i in 0..4 {
        assert_eq!(
            out[i],
            bath.apply(v[i], rng.event(6 + i as u64, 2).standard_normal_f64())
                .unwrap()
        );
    }
    assert!(bath.apply_indexed(&v, &mut out, rng, u64::MAX, 0).is_err());
}
