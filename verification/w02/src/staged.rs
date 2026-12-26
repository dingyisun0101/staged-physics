//! Stage every transition through independently usable public APIs.
use crate::{Case, Engine, H, HEAT, JUMP, PERIOD, Result, SEED, State};
use staged_physics::{
    Axis, Baoab, Dimensionless, Displacement, Model, RungeKutta4, Velocity,
    compute::{
        Automatic, Cpu, ExecutionContext, Gpu, Inputs, Measurement, Projection, Reader, Required,
        Run,
    },
    math::random::{ExperimentRng, NormalTransform, Purpose, Stream, domain},
};

struct Staged {
    run: Run,
    q: Displacement<Dimensionless>,
    v: Velocity<Dimensionless>,
    energy: Measurement<f64>,
    heat: Option<Reader<u64>>,
    jump: Option<Reader<u64>>,
    chain: bool,
}
impl Engine for Staged {
    fn advance(&mut self) -> Result<()> {
        Ok(self.run.execute_steps(u64::try_from(PERIOD)?)?)
    }
    fn energy(&mut self) -> Result<f64> {
        Ok(self.run.observe(&self.energy)?)
    }
    fn finish(self: Box<Self>) -> Result<(State, [u64; 2])> {
        let mut clocks = [0; 2];
        for (k, field) in [&self.heat, &self.jump].into_iter().enumerate() {
            if let Some(field) = field {
                clocks[k] = self.run.observe(field.field())?[0];
            }
        }
        let q = if self.chain {
            self.run.observe(self.q.field())?
        } else {
            vec![]
        };
        Ok((
            State {
                q,
                v: self.run.observe(self.v.field())?,
            },
            clocks,
        ))
    }
}

pub(super) fn prepare(mode: &str, case: Case, y: State) -> Result<Box<dyn Engine>> {
    let ctx = ExecutionContext::declare();
    let ctx = if matches!(mode, "cpu4" | "automatic") {
        ctx.cpu_workers(4.try_into()?)?
    } else {
        ctx
    };
    let ctx = if matches!(mode, "cuda" | "automatic") {
        ctx.grant_gpu(Projection {
            cpu_ps: 1000,
            gpu_ps: 200,
            cpu_fixed_ns: 0,
            gpu_fixed_ns: 1000,
        })
    } else {
        ctx
    }
    .select_device(match mode {
        "cuda" => Required(Gpu),
        "automatic" => Automatic,
        "cpu1" | "cpu4" => Required(Cpu),
        _ => return Err("bad mode".into()),
    });
    let normal = Purpose::named("w02.heat").standard_normal_f64(NormalTransform::Host);
    let word = Purpose::named("w02.jump").word(0);
    let real = Purpose::named("w02.jump").unit_f64(0);
    let experiment = ExperimentRng::splitmix64_v1(
        73,
        [Stream::independent("w02", 0)],
        [
            normal.purpose(),
            if case.real {
                real.purpose()
            } else {
                word.purpose()
            },
        ],
    )?;
    assert_eq!(
        (
            experiment.resolved_seed("w02", 0)?,
            domain("w02.heat"),
            domain("w02.jump")
        ),
        (SEED, HEAT, JUMP)
    );
    let manifest = staged_physics::compute::Executor::manifest(
        &staged_physics::compute::ExecutionContext::declare(),
    );
    let model = Model::resolve(manifest, Dimensionless)?;
    let chain = model.spring_chain(1., 1.)?;
    let axis = Axis::with_length(y.v.len())?;
    let mut q = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let energy = chain.energy(&q, &v)?;
    let mut data = Inputs::new();
    v.bind(&mut data, y.v)?;
    let mut program = manifest.program();
    if case.chain {
        q.bind(&mut data, y.q)?;
        chain.bind_coupling(&mut data, 1.)?;
        program = program.retain(&energy);
    }
    let mut heat = None;
    if case.heat {
        let mut events = normal.events_for(manifest, &experiment, "w02", 0)?;
        let stage = if case.chain {
            chain
                .dynamics(&mut q, &mut v)?
                .langevin(0.5, 2.)?
                .integrate(Baoab, H, &mut events)?
        } else {
            chain.bath_step(&mut v, &mut events, 0.5, 2., H)?
        };
        program = program.transition(stage);
        events.bind(&mut data, &experiment, "w02", 0, 11)?;
        heat = Some(events.next_event().reader());
    } else if case.chain {
        program = program.transition(chain.dynamics(&mut q, &mut v)?.integrate(RungeKutta4, H)?);
    }
    let mut jump = None;
    if case.jump {
        macro_rules! impulse {
            ($purpose:expr,$law:expr) => {{
                let mut events = $purpose.events_for(manifest, &experiment, "w02", 0)?;
                program =
                    program.transition(chain.impulses(&mut v, &mut events, 1. / 32., $law)?);
                events.bind(&mut data, &experiment, "w02", 0, 23)?;
                jump = Some(events.next_event().reader());
            }};
        }
        if case.real {
            impulse!(real, |u| u.scalar_multiplication(2.).scalar_subtraction(1.));
        } else {
            impulse!(word, |w| w.bit::<63>().select(1., -1.));
        }
    }
    let plan = program.prepare(&ctx)?;
    eprintln!(
        "provider={} bytes={}",
        plan.provider(),
        plan.storage_bytes()
    );
    Ok(Box::new(Staged {
        run: plan.instantiate(data)?,
        q,
        v,
        energy,
        heat,
        jump,
        chain: case.chain,
    }))
}
