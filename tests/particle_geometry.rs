//! W04 geometric forces at successive positions in one prepared program.
//! The three-particle reference visits each unordered pair exactly once.
#![cfg(feature = "chain")]

use staged_physics::{
    Axis, LinearSpring,
    compute::{Error, ExecutionContext, Inputs, Measurement, Result},
    math::{CartesianSpace, PairMode, PairWorkspace, Real, ResultIn, Tensor, ThisObject},
};

/// Membership follows pairs (0,1), (0,2), (1,2). The two force components
/// stay in logical particle order for both geometries.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Interactions {
    active: [bool; 3],
    forces: [[f64; 2]; 3],
}

/// A fixed cutoff and spring coefficient make the expected forces exact.
fn interactions(space: CartesianSpace<2>, positions: &Tensor<Real>) -> Measurement<Interactions> {
    let spring = LinearSpring::new(2.0).unwrap();
    crate::resolved::manifest().measure("geometric forces", positions.field(), move |x| {
        let point = |i: usize| [x[2 * i], x[2 * i + 1]];
        let mut result = Interactions {
            active: [false; 3],
            forces: [[0.0; 2]; 3],
        };
        for (slot, (i, j)) in [(0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
            let d = space
                .displacement(point(i), point(j))
                .map_err(|_| Error::Kernel("invalid particle displacement"))?;
            // Half-grid inputs make this squared comparison exact and
            // independent of the versioned length implementation.
            if d[0] * d[0] + d[1] * d[1] <= 1.5 * 1.5 {
                result.active[slot] = true;
                for (axis, component) in d.into_iter().enumerate() {
                    let on_j = spring.force(component);
                    result.forces[i][axis] -= on_j;
                    result.forces[j][axis] += on_j;
                }
            }
        }
        Ok(result)
    })
}

/// Check the native index against the prepared all-pairs measurement.
/// Reuse the same scratch for both geometries at each position version.
fn check_index(
    space: CartesianSpace<2>,
    work: &mut PairWorkspace,
    x: &[f64],
    expected: Interactions,
) {
    let (points, tail) = x.as_chunks::<2>();
    assert!(tail.is_empty());
    let view = space.neighbors(points, 1.5).unwrap();
    let mut active = [false; 3];
    let mut forces = [[0.0; 2]; 3];
    for hit in view.indexed_pairs(PairMode::Unordered, work).unwrap() {
        let [i, j] = hit.pair.endpoints();
        let slot = match [i, j] {
            [0, 1] => 0,
            [0, 2] => 1,
            [1, 2] => 2,
            _ => panic!("unexpected endpoint order"),
        };
        assert!(!active[slot]);
        active[slot] = true;
        for (axis, d) in hit.displacement.into_iter().enumerate() {
            forces[i][axis] += 2.0 * d;
            forces[j][axis] -= 2.0 * d;
        }
    }
    assert_eq!(Interactions { active, forces }, expected);
}

#[test]
fn crossing_a_box_corner_and_changing_partners_preserves_particle_order() -> Result<()> {
    let particles = Axis::with_length(3)?;
    let components = Axis::with_length(2)?;
    let mut positions = staged_physics::math::Slots::from(crate::resolved::double())
        .tensor([&particles, &components])?;
    let increment = staged_physics::math::Slots::from(crate::resolved::double())
        .tensor([&particles, &components])?;
    let free = CartesianSpace::open().unwrap();
    let cell = CartesianSpace::periodic([10.0, 8.0]).unwrap();
    let open = interactions(free, &positions);
    let periodic = interactions(cell, &positions);
    let mut work = PairWorkspace::new(particles.length()).unwrap();
    let step = crate::resolved::manifest().ordered(&mut positions, |mut x| {
        (&mut x)
            .result_in(ThisObject)
            .tensor_addition(&increment)
            .finish()
    })?;
    let plan = crate::resolved::manifest()
        .program()
        .transition(step)
        .retain(&open)
        .retain(&periodic)
        .prepare(&ExecutionContext::declare())?;
    let mut inputs = Inputs::new();
    positions.bind(&mut inputs, [0.5, 0.5, 9.5, 7.5, 3.5, 1.5])?;
    increment.bind(&mut inputs, [2.0, 0.0, 0.0, 0.0, 0.0, 0.0])?;
    let mut run = plan.instantiate(inputs)?;
    let none = Interactions {
        active: [false; 3],
        forces: [[0.0; 2]; 3],
    };
    assert_eq!(run.observe(&open)?, none);
    assert_eq!(
        run.observe(&periodic)?,
        Interactions {
            active: [true, false, false],
            forces: [[-2.0, -2.0], [2.0, 2.0], [0.0; 2]],
        }
    );
    let compare = |run: &staged_physics::compute::Run, work: &mut PairWorkspace| -> Result<()> {
        let x = run.observe(positions.field())?;
        check_index(free, work, &x, run.observe(&open)?);
        check_index(cell, work, &x, run.observe(&periodic)?);
        Ok(())
    };
    compare(&run, &mut work)?;
    // Geometry is a read. The program still holds the original coordinates.
    assert_eq!(
        run.observe(positions.field())?,
        [0.5, 0.5, 9.5, 7.5, 3.5, 1.5]
    );
    for expected in [
        Interactions {
            active: [false, true, false],
            forces: [[2.0, 2.0], [0.0; 2], [-2.0, -2.0]],
        },
        Interactions {
            active: [false, true, false],
            forces: [[-2.0, 2.0], [0.0; 2], [2.0, -2.0]],
        },
        none,
    ] {
        run.execute()?;
        compare(&run, &mut work)?;
        assert_eq!(run.observe(&open)?, expected);
        assert_eq!(run.observe(&periodic)?, expected);
    }
    Ok(())
}

#[cfg(feature = "state")]
#[path = "support/manifest.rs"]
mod resolved;
