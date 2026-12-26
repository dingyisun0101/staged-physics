//! Check the laws against jump identities and analytic bath moments.
//! These tests have no execution backend and make no sampling-quality claim.
use staged_physics::{FrictionRate, Impulse, LangevinBath, Mass, ThermalEnergy, TimeStep};

#[test]
fn momentum_and_work_are_signed() {
    let m = 4.0;
    let v = -1.25;
    for j in [-2.0, 0.0, 2.0, 10.0] {
        let next = Impulse(j).apply(Mass(m), v).unwrap();
        assert_eq!(m * (next - v), j);
        assert_eq!(0.5 * m * (next * next - v * v), j * v + j * j / (2.0 * m));
    }
    assert_eq!(
        Impulse(0.0).apply(Mass(m), -0.0).unwrap().to_bits(),
        (-0.0f64).to_bits()
    );
}

#[test]
fn isolated_bath_preserves_equilibrium_variance() {
    // gamma h = ln(2) gives exact target decay 1/2. Two symmetric points
    // integrate the first two moments of an affine Gaussian map exactly.
    let bath = LangevinBath::new(
        FrictionRate(2.0 * std::f64::consts::LN_2),
        ThermalEnergy(6.0),
    )
    .unwrap();
    let step = bath.velocity_step(Mass(2.0), TimeStep(0.5)).unwrap();
    let plus = step.apply(4.0, 1.0).unwrap();
    let minus = step.apply(4.0, -1.0).unwrap();
    let mean = (plus + minus) / 2.0;
    let variance = ((plus - mean).powi(2) + (minus - mean).powi(2)) / 2.0;
    let eps = 16.0 * f64::EPSILON;
    assert!((mean - 2.0).abs() <= eps);
    assert!((variance - 2.25).abs() <= eps);
    assert!((0.25 * 3.0 + variance - 3.0).abs() <= eps);
}

#[test]
fn limits_and_weak_bath() {
    let prepare = |rate, theta| {
        LangevinBath::new(FrictionRate(rate), ThermalEnergy(theta))
            .unwrap()
            .velocity_step(Mass(1.0), TimeStep(1.0))
            .unwrap()
    };
    assert_eq!(
        prepare(0.0, 2.0).apply(-0.0_f64, 7.0).unwrap().to_bits(),
        (-0.0f64).to_bits()
    );
    assert_eq!(
        prepare(std::f64::consts::LN_2, 0.0)
            .apply(6.0, -7.0)
            .unwrap(),
        3.0
    );
    // At gamma h = 5e-21 the omitted relative correction to sqrt(2 gamma h)
    // is smaller than one ulp. Directly subtracting the decay squared loses it all.
    let weak = prepare(5e-21, 1.0).apply(0.0, 1.0).unwrap();
    assert!((weak / 1e-10 - 1.0).abs() <= 4.0 * f64::EPSILON);
    let large = LangevinBath::new(FrictionRate(1000.0), ThermalEnergy(1e300))
        .unwrap()
        .velocity_step(Mass(1e-300), TimeStep(1.0))
        .unwrap();
    assert!((large.apply(1.0_f64, 1.0).unwrap() / 1e300 - 1.0).abs() <= 4.0 * f64::EPSILON);
}

#[test]
fn invalid_inputs_and_unrepresentable_results_fail() {
    let bath = LangevinBath::new(FrictionRate(1.0), ThermalEnergy(1.0)).unwrap();
    let step = bath.velocity_step(Mass(1.0), TimeStep(1.0)).unwrap();
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, 0.0] {
        assert!(Impulse(1.0).apply(Mass(x), 1.0).is_err());
        assert!(bath.velocity_step(Mass(x), TimeStep(1.0)).is_err());
        assert!(bath.velocity_step(Mass(1.0), TimeStep(x)).is_err());
        if x != 0.0 {
            assert!(LangevinBath::new(FrictionRate(x), ThermalEnergy(1.0)).is_err());
            assert!(LangevinBath::new(FrictionRate(1.0), ThermalEnergy(x)).is_err());
        }
        if !x.is_finite() {
            assert!(Impulse(x).apply(Mass(1.0), 1.0).is_err());
            assert!(Impulse(0.0).apply(Mass(1.0), x).is_err());
            assert!(step.apply(1.0, x).is_err());
            assert!(step.apply(x, 1.0).is_err());
        }
    }
    assert!(Impulse(f64::MAX).apply(Mass(0.5), 0.0).is_err());
    assert!(step.apply(f64::MAX, f64::MAX).is_err());
}
