//! W04 host contract for two connections between the same fixed endpoints.
//! The script supplies accepted events, independent of search and force laws.
#![cfg(feature = "chain")]

use staged_physics::{
    compute::{
        CheckpointSchema, Error, ExecutionContext, Field, Inputs, Measurement, Plan, Result, Run,
    },
    math::random::{IndexedRng, domain},
};

/// The fixture uses a fixed resolved seed and one immutable mark per lifetime.
const SEED: u64 = 71;
const MARK: u64 = domain("w04.connection.mark.v1");

/// Each output row is empty, moves an existing link or accepts a formation
/// with a unique model-supplied event key within this step.
#[derive(Clone, Copy)]
enum Change {
    Empty,
    Keep(usize),
    Form(u64),
}
use Change::{Empty, Form, Keep};

/// Retire the highest ID before restart. The survivor changes rows, then
/// another formation at the very same endpoints reuses its former row.
const SCRIPT: [[Change; 2]; 3] = [[Form(17), Form(5)], [Keep(1), Empty], [Keep(0), Form(17)]];

/// Scatter into private rows. Number the accepted formations by their logical
/// keys, even when the provider encountered them in the opposite order.
fn advance_links(
    changes: &[Change; 2],
    mut order: [usize; 2],
    old: &[u64],
    mut issued: u64,
    next: &mut [u64],
) -> Result<u64> {
    order.sort_unstable_by_key(|&row| match changes[row] {
        Form(key) => Some(key),
        _ => None,
    });
    let mut previous = None;
    for row in order {
        next[row] = match changes[row] {
            Empty => 0,
            Keep(from) => old[from],
            Form(key) => {
                if previous == Some(key) {
                    return Err(Error::Kernel("duplicate formation key"));
                }
                previous = Some(key);
                issued = issued
                    .checked_add(1)
                    .ok_or(Error::Kernel("connection IDs exhausted"))?;
                issued
            }
        };
    }
    Ok(issued)
}

/// Each retained field is portable. The derived mark has no generator cursor.
struct Fixture {
    plan: Plan,
    schema: CheckpointSchema,
    step: Field<u64>,
    ids: Field<u64>,
    issued: Field<u64>,
    marks: Measurement<Vec<u64>>,
}

impl Fixture {
    /// Visit the output rows in either order while preserving logical event keys.
    fn new(order: [usize; 2]) -> Result<Self> {
        let mut step = crate::resolved::manifest().field(staged_physics::compute::Counter, [])?;
        let mut ids = crate::resolved::manifest().field(staged_physics::compute::Counter, [2])?;
        let mut issued = crate::resolved::manifest().field(staged_physics::compute::Counter, [])?;
        let marks = crate::resolved::manifest().array("marks", &ids, 2, |ids, out| {
            let draws = IndexedRng::splitmix64_v1(SEED).at(0, MARK);
            for (&id, mark) in ids.iter().zip(out) {
                *mark = if id == 0 {
                    0
                } else {
                    draws.event(id, 0).word(0)
                };
            }
            Ok(())
        })?;
        let advance = crate::resolved::manifest().simultaneous(
            (&mut step, &mut ids, &mut issued),
            |(mut step, mut ids, mut issued)| {
                step.update("advance script", |old, next| {
                    next[0] = old[0].checked_add(1).ok_or(Error::StepOverflow)?;
                    Ok(())
                })?;
                ids.update_pair_with(
                    &mut issued,
                    "connections",
                    step.read(),
                    move |(old, issued), step, (next, high)| {
                        let index = usize::try_from(step[0]).map_err(|_| Error::StepOverflow)?;
                        let changes = SCRIPT.get(index).ok_or(Error::Kernel("end of script"))?;
                        high[0] = advance_links(changes, order, old, issued[0], next)?;
                        Ok(())
                    },
                )
            },
        )?;
        let plan = crate::resolved::manifest()
            .program()
            .transition(advance)
            .retain(&marks)
            .prepare(&ExecutionContext::declare())?;
        let mut schema = plan.checkpoint_schema("w04-pair-3-7-seed71-mark-v1", 1)?;
        schema.field("step", &step)?;
        schema.field("connection_ids", &ids)?;
        schema.field("issued", &issued)?;
        Ok(Self {
            plan,
            schema,
            step,
            ids,
            issued,
            marks,
        })
    }

    /// No links are active initially. Earlier lifetimes may have ended.
    fn start(&self, issued: u64) -> Result<Run> {
        let mut inputs = Inputs::new();
        inputs.bind_shaped(&self.step, [], [0])?;
        inputs.bind(&self.ids, [0, 0])?;
        inputs.bind_shaped(&self.issued, [], [issued])?;
        self.plan.instantiate(inputs)
    }

    /// Include the issue count even if the largest live ID has decreased.
    fn archive(&self, run: &Run) -> Result<Vec<u8>> {
        self.schema.export(&run.checkpoint()?)
    }
}

#[test]
fn reforming_a_link_preserves_only_the_survivors_identity_and_mark() -> Result<()> {
    let forward = Fixture::new([0, 1])?;
    let reverse = Fixture::new([1, 0])?;
    let mut a = forward.start(0)?;
    let mut b = reverse.start(0)?;
    let draw = IndexedRng::splitmix64_v1(SEED).at(0, MARK);
    let [first, second, third] = [1, 2, 3].map(|id| draw.event(id, 0).word(0));
    assert_ne!(second, third);
    for (ids, marks, issued) in [
        ([2, 1], [second, first], 2),
        ([1, 0], [first, 0], 2),
        ([1, 3], [first, third], 3),
    ] {
        a.execute()?;
        b.execute()?;
        for (model, run) in [(&forward, &a), (&reverse, &b)] {
            assert_eq!(run.observe(&model.ids)?, ids);
            assert_eq!(run.observe(&model.marks)?, marks);
            assert_eq!(run.observe(&model.issued)?, [issued]);
        }
        let bytes = forward.archive(&a)?;
        assert_eq!(bytes, reverse.archive(&b)?);
        if a.completed_steps() == 2 {
            b = reverse.schema.import(&bytes)?.into_run()?;
        }
    }
    Ok(())
}

#[test]
fn exhausted_ids_leave_the_accepted_state_unchanged() -> Result<()> {
    let model = Fixture::new([1, 0])?;
    // The first two births fit exactly. Retiring the last ID cannot free it.
    let mut run = model.start(u64::MAX - 2)?;
    run.execute_steps(2)?;
    assert_eq!(run.observe(&model.ids)?, [u64::MAX - 1, 0]);
    assert_eq!(run.observe(&model.issued)?, [u64::MAX]);
    let before = model.archive(&run)?;
    for _ in 0..2 {
        assert!(
            matches!(run.execute(), Err(Error::Execution {completed_steps: 2, cause, ..})
            if *cause == Error::Kernel("connection IDs exhausted"))
        );
        assert_eq!(model.archive(&run)?, before);
    }
    Ok(())
}

#[test]
fn a_partially_numbered_batch_never_publishes() -> Result<()> {
    let model = Fixture::new([0, 1])?;
    let mut run = model.start(u64::MAX - 1)?;
    let before = model.archive(&run)?;
    // The first formation has already written the last valid ID to scratch.
    assert!(
        matches!(run.execute(), Err(Error::Execution { completed_steps: 0, cause, .. })
        if *cause == Error::Kernel("connection IDs exhausted"))
    );
    assert_eq!(model.archive(&run)?, before);
    Ok(())
}

#[cfg(feature = "state")]
#[path = "support/manifest.rs"]
mod resolved;
