//! Match whole physical schedules during preparation. All descriptions
//! hold read-only identities. The logical transitions retain write authority.
use crate::{
    BathStep, Result,
    compute::{DeviceSchedule, DeviceStage, Field, Reader, ReductionKey, Transition},
    cuda, cuda_local,
    math::random::CudaEvents,
};

pub(super) struct Chain {
    pub x: Reader<f64>,
    pub v: Reader<f64>,
    pub coupling: Reader<f64>,
    pub energy: ReductionKey<f64>,
    pub parameters: (f64, f64, f64),
    pub thermal: Option<(CudaEvents, BathStep)>,
}

/// A local update can modify only the specified velocity field and clock.
pub(super) struct Local {
    pub velocity: Reader<f64>,
    pub events: CudaEvents,
    pub source: String,
}

enum Stage {
    Chain(Chain),
    Bath(Local),
    Impulse(Local),
}

pub(super) fn chain(
    step: Transition,
    energy: &ReductionKey<f64>,
    (x, v, c): (&Field<f64>, &Field<f64>, &Field<f64>),
    parameters: (f64, f64, f64),
    thermal: Option<(CudaEvents, BathStep)>,
) -> Result<Transition> {
    step.with_device_stage(Stage::Chain(Chain {
        x: x.reader(),
        v: v.reader(),
        coupling: c.reader(),
        energy: energy.clone(),
        parameters,
        thermal,
    }))
}

pub(super) fn bath(
    step: Transition,
    v: &Field<f64>,
    events: CudaEvents,
    bath: BathStep,
) -> Result<Transition> {
    let source = cuda::bath_source(&events, bath, "");
    step.with_device_stage(Stage::Bath(Local {
        velocity: v.reader(),
        events,
        source,
    }))
}

pub(super) fn impulse(
    step: Transition,
    v: &Field<f64>,
    events: CudaEvents,
    scale: f64,
    mass: f64,
    law: String,
) -> Result<Transition> {
    let source = format!(
        r#"
{}
{law}
__device__ __forceinline__ double apply_impulse(double v, staged_random_v1::Step step,
        unsigned long long i, unsigned int* failed) {{
    const auto sample = staged_random_v1::sample_1(step,i,0ULL);
    unsigned int invalid = 0u;
    const double j = ({scale:.17e}) * staged_local_law(sample,&invalid);
    // Both signs of zero leave the input velocity (including its sign) intact.
    const bool zero = (__double_as_longlong(j) & 0x7fffffffffffffffLL) == 0;
    const double result = zero ? v : v + j / ({mass:.17e});
    if (invalid | law_nonfinite(j) | law_nonfinite(result)) atomicExch(failed,1u);
    return result;
}}
"#,
        events.source()
    );
    step.with_device_stage(Stage::Impulse(Local {
        velocity: v.reader(),
        events,
        source,
    }))
}

impl DeviceStage for Stage {
    fn compose(stages: &[&Self], schedule: &mut DeviceSchedule<'_>) -> Result<()> {
        match stages {
            [Self::Chain(chain)] => cuda::offer(schedule, chain, None),
            [Self::Chain(chain), Self::Impulse(jump)]
                if chain.v.same_field(&jump.velocity)
                    && !chain
                        .thermal
                        .as_ref()
                        .is_some_and(|(heat, _)| heat.same_sequence(&jump.events)) =>
            {
                cuda::offer(schedule, chain, Some(jump))
            }
            [Self::Bath(bath)] => cuda_local::offer(schedule, Some(bath), None),
            [Self::Impulse(jump)] => cuda_local::offer(schedule, None, Some(jump)),
            [Self::Bath(bath), Self::Impulse(jump)]
                if bath.velocity.same_field(&jump.velocity)
                    && !bath.events.same_sequence(&jump.events) =>
            {
                cuda_local::offer(schedule, Some(bath), Some(jump))
            }
            _ => Ok(()),
        }
    }
}
