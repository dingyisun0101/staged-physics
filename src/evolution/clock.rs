//! Time and physical transition count advance in one checked mathematical update.
use crate::{
    native::{
        IntegerKind, Real, RealOperation, domain_error, integer_kind, lower_real, read_counter,
        require, write_counter,
    },
    state::Clock,
};
use staged_math::{
    Result,
    execution::Update,
    kernel::{KernelBinding, KernelInputs, KernelOutputs, KernelPort, KernelUpdate},
    scalar::Scalar,
};
/// Describes one positive time increment and exact transition-count increment.
/// Append after the physical operations in an ordered plan. It is not a scheduler.
///
/// Returns a deferred effect. Numerical state changes only when the composed run executes.
pub fn advance_clock(clock: &mut Clock, time_step: &Scalar) -> Result<Update> {
    let mut kernel = KernelUpdate::declare("advance physical clock")?;
    let time = kernel.read(clock.time());
    let step = kernel.read(time_step);
    let count = kernel.read(clock.transitions());
    let next_time = kernel.write_result_to(clock.time_mut());
    let next_count = kernel.write_result_to(clock.transitions_mut());
    require(&mut kernel, &time, &[&step, &next_time])?;
    kernel.require_same_representation(&count, &next_count)?;
    lower_real(
        kernel,
        time.clone(),
        ClockUpdate {
            time,
            step,
            count,
            next_time,
            next_count,
            kind: IntegerKind::U64,
        },
    )
}
/// Compiled time/count update.
#[derive(Clone)]
struct ClockUpdate {
    time: KernelPort,
    step: KernelPort,
    count: KernelPort,
    next_time: KernelPort,
    next_count: KernelPort,
    kind: IntegerKind,
}
impl RealOperation for ClockUpdate {
    fn bind(&mut self, binding: &KernelBinding) -> Result<()> {
        self.kind = integer_kind(binding.argument(&self.count)?)?;
        Ok(())
    }
    fn apply<R: Real>(
        &self,
        inputs: &KernelInputs<'_>,
        outputs: &mut KernelOutputs<'_>,
    ) -> Result<()> {
        let step = inputs.read::<R>(&self.step)?.get(0)?;
        if step <= R::zero() {
            return Err(domain_error("physical time step must be strictly positive"));
        }
        let time = inputs.read::<R>(&self.time)?.get(0)?;
        let next = read_counter(inputs, &self.count, self.kind)?
            .checked_add(1)
            .ok_or_else(|| domain_error("physical transition counter exhausted"))?;
        outputs.write(&self.next_time, |result: &mut [R]| {
            result[0] = time + step;
            Ok(())
        })?;
        write_counter(outputs, &self.next_count, self.kind, next)
    }
}
