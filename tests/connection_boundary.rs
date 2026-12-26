//! W04 timing check in a single signed separation coordinate with unit reduced mass.
//! The cutoffs, springs and unit step are test data, independent of the W04 law.
#![cfg(feature = "chain")]

use staged_physics::{
    LinearSpring, RungeKutta4,
    compute::{Error, ExecutionContext, Field, Inputs, Plan, Result, Run},
};

/// Integrate q' = v and v' = a(q) for one unit of time. The stage positions
/// can change geometric membership. The same connection ID supplies every stage.
fn motion(q: f64, v: f64, id: u64, spring: LinearSpring) -> (f64, f64) {
    let acceleration = |x: f64| {
        let geometric = if x.abs() <= 1.0 { spring.force(x) } else { 0.0 };
        let persistent = if id != 0 { spring.force(x) } else { 0.0 };
        geometric + persistent
    };
    let a1 = acceleration(q);
    let v2 = v + 0.5 * a1;
    let a2 = acceleration(q + 0.5 * v);
    let v3 = v + 0.5 * a2;
    let a3 = acceleration(q + 0.5 * v2);
    let v4 = v + a3;
    let a4 = acceleration(q + v3);
    (
        RungeKutta4.advance(q, 1.0, [v, v2, v3, v4]),
        RungeKutta4.advance(v, 1.0, [a1, a2, a3, a4]),
    )
}

/// One prepared program with an explicit lifecycle transition after motion.
struct Pair {
    plan: Plan,
    q: Field<f64>,
    v: Field<f64>,
    id: Field<u64>,
    issued: Field<u64>,
}

impl Pair {
    fn new() -> Result<Self> {
        let mut q = crate::resolved::double().real([])?;
        let mut v = crate::resolved::double().real([])?;
        let mut id = crate::resolved::manifest().field(staged_physics::compute::Counter, [])?;
        let mut issued = crate::resolved::manifest().field(staged_physics::compute::Counter, [])?;
        let spring = LinearSpring::new(3.0).unwrap();
        let integrate =
            crate::resolved::manifest().simultaneous((&mut q, &mut v), |(mut q, mut v)| {
                q.update_pair_with(&mut v, "motion", &id, move |(q, v), id, (x, u)| {
                    (x[0], u[0]) = motion(q[0], v[0], id[0], spring);
                    Ok(())
                })
            })?;
        let boundary = crate::resolved::manifest().simultaneous(
            (&mut id, &mut issued),
            |(mut id, mut issued)| {
                id.update_pair_with(
                    &mut issued,
                    "boundary",
                    &q,
                    |(id, issued), q, (link, high)| {
                        high[0] = issued[0];
                        link[0] = if id[0] == 0 && q[0].abs() <= 1.0 {
                            high[0] = issued[0]
                                .checked_add(1)
                                .ok_or(Error::Kernel("connection IDs exhausted"))?;
                            high[0]
                        } else if q[0].abs() > 1.5 {
                            0
                        } else {
                            id[0]
                        };
                        Ok(())
                    },
                )
            },
        )?;
        let plan = crate::resolved::manifest()
            .program()
            .transition(integrate)
            .transition(boundary)
            .prepare(&ExecutionContext::declare())?;
        Ok(Self {
            plan,
            q,
            v,
            id,
            issued,
        })
    }

    /// Begin outside the cutoff with no active connection.
    fn start(&self, speed: f64, issued: u64) -> Result<Run> {
        let mut inputs = Inputs::new();
        inputs.bind_shaped(&self.q, [], [-2.0])?;
        inputs.bind_shaped(&self.v, [], [speed])?;
        inputs.bind_shaped(&self.id, [], [0])?;
        inputs.bind_shaped(&self.issued, [], [issued])?;
        self.plan.instantiate(inputs)
    }

    /// All reference results are exactly representable in binary64.
    fn check(&self, run: &Run, q: f64, v: f64, id: u64, issued: u64) -> Result<()> {
        assert_eq!(run.observe(&self.q)?, [q]);
        assert_eq!(run.observe(&self.v)?, [v]);
        assert_eq!(run.observe(&self.id)?, [id]);
        assert_eq!(run.observe(&self.issued)?, [issued]);
        Ok(())
    }
}

#[test]
fn transient_contact_changes_motion_without_forming_a_connection() -> Result<()> {
    let pair = Pair::new()?;
    let mut run = pair.start(5.0, 0)?;
    run.execute()?;
    // Stage positions (-2, 1/2, 1/2, 9/4) give accelerations (0, -3/2, -3/2, 0).
    // Free flight would end at (3, 5). Both boundaries lie outside the cutoff.
    pair.check(&run, 2.5, 4.0, 0, 0)
}

#[test]
fn formation_and_breakage_read_the_integrated_position_in_each_step() -> Result<()> {
    let pair = Pair::new()?;
    let mut run = pair.start(2.0, 0)?;
    run.execute()?;
    // Stage positions (-2, -1, -1, 3/2). Only the integrated endpoint is +1.
    pair.check(&run, 1.0, 4.0, 1, 1)?;
    let checkpoint = run.checkpoint()?;
    run.execute()?;
    // The connection still contributes at all four stages (1, 3, 3/2, 1/2).
    // The last stage is inside the cutoff but the integrated endpoint breaks it.
    pair.check(&run, 1.75, -2.0, 0, 1)?;
    let mut resumed = checkpoint.into_run()?;
    resumed.execute()?;
    pair.check(&resumed, 1.75, -2.0, 0, 1)?;
    let mut batched = pair.start(2.0, 0)?;
    batched.execute_steps(2)?;
    pair.check(&batched, 1.75, -2.0, 0, 1)
}

#[test]
fn failed_formation_discards_the_integrated_motion_too() -> Result<()> {
    let pair = Pair::new()?;
    let mut run = pair.start(2.0, u64::MAX)?;
    assert!(
        matches!(run.execute(), Err(Error::Execution { completed_steps: 0, cause, .. })
        if *cause == Error::Kernel("connection IDs exhausted"))
    );
    pair.check(&run, -2.0, 2.0, 0, u64::MAX)
}

#[cfg(feature = "state")]
#[path = "support/manifest.rs"]
mod resolved;
