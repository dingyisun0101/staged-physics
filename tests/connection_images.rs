//! Image choice is part of a connection law. These rules need no compute runtime.
use staged_physics::{
    ConnectionImage, LinearSpring,
    math::{CartesianSpace, GeometryError},
};

#[test]
fn only_the_nearest_image_spring_reverses_at_half_a_period() -> Result<(), GeometryError> {
    let cell = CartesianSpace::periodic([10.0])?;
    let spring = LinearSpring::new(1.0).unwrap();
    let a = [0.0];
    let nearest = ConnectionImage::Nearest;
    let bond = ConnectionImage::continuous(&cell, a, [4.9])?;
    for image in [nearest, bond] {
        assert_eq!(image.displacement(&cell, a, [4.9])?, [4.9]);
    }
    assert_eq!(spring.force(nearest.displacement(&cell, a, [5.1])?[0]), 4.9);
    assert_eq!(spring.force(bond.displacement(&cell, a, [5.1])?[0]), -5.1);
    // A new lifetime starts at the nearest image, even for the same endpoints.
    let reformed = ConnectionImage::continuous(&cell, a, [5.1])?;
    assert_eq!(reformed.displacement(&cell, a, [5.1])?, [-4.9]);
    Ok(())
}

#[test]
fn wrapped_and_unwrapped_motion_agree_across_multiple_boxes() -> Result<(), GeometryError> {
    let cell = CartesianSpace::periodic([10.0, 8.0])?;
    let a = [9.0, 1.0];
    let b = [1.0, 7.0];
    let bond = ConnectionImage::continuous(&cell, a, b)?;
    assert_eq!(bond, ConnectionImage::Continuous([1, -1]));
    // The first endpoint crosses in both directions, as does the second.
    let stage = bond.after_crossings(&cell, [2, -1], [-1, 2])?;
    assert_eq!(stage, ConnectionImage::Continuous([-2, 2]));
    let wrapped = stage.displacement(&cell, [3.0, 6.0], [8.0, 2.0])?;
    assert_eq!(wrapped, [-15.0, 12.0]);
    assert_eq!(
        bond.displacement(&cell, [23.0, -2.0], [-2.0, 18.0])?,
        wrapped
    );
    // Dropping a trial keeps the original accepted image. A common translation cancels.
    assert_eq!(bond.displacement(&cell, a, b)?, [2.0, -2.0]);
    assert_eq!(bond.after_crossings(&cell, [2, -1], [2, -1])?, bond);
    assert_eq!(
        ConnectionImage::Nearest.after_crossings(&cell, [2, -1], [-1, 2])?,
        ConnectionImage::Nearest
    );
    Ok(())
}

#[cfg(feature = "chain")]
mod restart {
    use super::*;
    use staged_physics::compute::{
        CheckpointSchema, Error, ExecutionContext, Field, Inputs, Measurement, Plan, Result, Run,
    };

    /// The first endpoint stays at 9. The other moves four units per step.
    /// Two read-only laws share the moving point, only one needs image state.
    struct Pair {
        plan: Plan,
        schema: CheckpointSchema,
        x: Field<f64>,
        offset: Field<i64>,
        displacements: Measurement<[f64; 2]>,
    }

    impl Pair {
        fn new() -> Result<Self> {
            let cell = CartesianSpace::periodic([10.0]).unwrap();
            let mut x = crate::resolved::double().real([])?;
            let mut offset = crate::resolved::manifest().field(
                staged_physics::math::integers(
                    crate::resolved::manifest(),
                    staged_physics::math::I64,
                ),
                [],
            )?;
            let displacements = crate::resolved::manifest().measure(
                "displacements",
                (&x, &offset),
                move |(x, n)| {
                    let evaluate = |image: ConnectionImage<1>| {
                        image
                            .displacement(&cell, [9.0], [x[0]])
                            .map(|d| d[0])
                            .map_err(|_| Error::Kernel("invalid displacement"))
                    };
                    Ok([
                        evaluate(ConnectionImage::Nearest)?,
                        evaluate(ConnectionImage::Continuous([n[0]]))?,
                    ])
                },
            );
            let step = crate::resolved::manifest().simultaneous(
                (&mut x, &mut offset),
                |(mut x, mut offset)| {
                    x.update_pair_with(&mut offset, "wrap", (), move |(x, n), (), (next, image)| {
                        let raw = x[0] + 4.0;
                        let crossed = raw >= 10.0;
                        next[0] = if crossed { raw - 10.0 } else { raw };
                        let updated = ConnectionImage::Continuous([n[0]])
                            .after_crossings(&cell, [0], [i64::from(crossed)])
                            .map_err(|_| Error::Kernel("invalid image update"))?;
                        let ConnectionImage::Continuous([k]) = updated else {
                            unreachable!()
                        };
                        image[0] = k;
                        Ok(())
                    })
                },
            )?;
            let plan = crate::resolved::manifest()
                .program()
                .transition(step)
                .retain(&displacements)
                .prepare(&ExecutionContext::declare())?;
            let mut schema =
                plan.checkpoint_schema("w04-period10-endpoint9-step4-continuous", 1)?;
            schema.field("position", &x)?;
            schema.field("relative_image", &offset)?;
            Ok(Self {
                plan,
                schema,
                x,
                offset,
                displacements,
            })
        }

        fn start(&self, x: f64, offset: i64) -> Result<Run> {
            let mut inputs = Inputs::new();
            inputs.bind_shaped(&self.x, [], [x])?;
            inputs.bind_shaped(&self.offset, [], [offset])?;
            self.plan.instantiate(inputs)
        }

        fn archive(&self, run: &Run) -> Result<Vec<u8>> {
            self.schema.export(&run.checkpoint()?)
        }
    }

    #[test]
    fn restart_after_wrapping_preserves_the_selected_image() -> Result<()> {
        let a = Pair::new()?;
        let b = Pair::new()?;
        let mut run = a.start(1.0, 1)?;
        run.execute_steps(3)?;
        assert_eq!(run.observe(&a.x)?, [3.0]);
        assert_eq!(run.observe(&a.offset)?, [2]);
        let mut resumed = b.schema.import(&a.archive(&run)?)?.into_run()?;
        for expected in [[4.0, 14.0], [-2.0, 18.0], [2.0, 22.0], [-4.0, 26.0]] {
            assert_eq!(run.observe(&a.displacements)?, expected);
            assert_eq!(resumed.observe(&b.displacements)?, expected);
            assert_eq!(a.archive(&run)?, b.archive(&resumed)?);
            run.execute()?;
            resumed.execute()?;
        }
        assert_eq!(a.archive(&run)?, b.archive(&resumed)?);
        Ok(())
    }

    #[test]
    fn failed_crossing_preserves_the_position_and_image_together() -> Result<()> {
        let pair = Pair::new()?;
        let mut run = pair.start(8.0, 1_i64 << 53)?;
        let before = pair.archive(&run)?;
        assert!(
            matches!(run.execute(), Err(Error::Execution {completed_steps:0,cause,..})
            if *cause == Error::Kernel("invalid image update"))
        );
        assert_eq!(pair.archive(&run)?, before);
        Ok(())
    }
}

#[cfg(feature = "state")]
#[path = "support/manifest.rs"]
mod resolved;
