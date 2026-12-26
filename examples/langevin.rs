//! Two independent indexed mechanisms acting in a single prescribed step.
//! Run without arguments for a readable summary. Reference and resume write
//! the final archive to stdout so separate processes can compare every bit.

use staged_physics::{
    Axis, Baoab, Dimensionless, Displacement, Model, Velocity,
    compute::{Error, ExecutionContext, Gpu, Inputs, Projection, Required},
    math::random::{ExperimentRng, NormalTransform, Purpose, Stream},
};
use std::{env, fs, io::Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1).peekable();
    let cuda = args.next_if(|arg| arg == "--cuda").is_some();
    let args: Vec<_> = args.collect();
    let (transform, context, identity) = if cuda {
        // Explicit placement. The rates here are illustrative, not timing evidence.
        (
            NormalTransform::Cuda,
            ExecutionContext::declare()
                .grant_gpu(Projection {
                    cpu_ps: 1,
                    gpu_ps: 1,
                    cpu_fixed_ns: 0,
                    gpu_fixed_ns: 0,
                })
                .select_device(Required(Gpu)),
            "reduced/f64/m=k=1/baoab-dt=1-64/rate=0.5/thermal=2/post-sign=1-32/cuda-v1",
        )
    } else {
        (
            NormalTransform::Host,
            ExecutionContext::declare(),
            "reduced/f64/m=k=1/baoab-dt=1-64/rate=0.5/thermal=2/post-sign=1-32/host-v1",
        )
    };
    let normal = Purpose::named("chain.bath.v1").standard_normal_f64(transform);
    let sign = Purpose::named("chain.impulse.v1").word(0);
    let purposes = [normal.purpose(), sign.purpose()];
    // This example fixes the experiment. The v2 archive checks its full
    // canonical sampling record against the one declared in this process.
    let experiment =
        ExperimentRng::splitmix64_v1(73, [Stream::independent("driven", 0)], purposes)?;
    let manifest = staged_physics::compute::Executor::manifest(
        &staged_physics::compute::ExecutionContext::declare(),
    );
    let mut heat = normal.events_for(manifest, &experiment, "driven", 0)?;
    let mut jumps = sign.events_for(manifest, &experiment, "driven", 0)?;
    let model = Model::resolve(manifest, Dimensionless)?;
    let axis = Axis::with_length(3)?;
    let mut q = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(1.0, 1.0)?;
    let energy = chain.energy(&q, &v)?;
    let initial = energy.at_initialization();
    let step = chain
        .dynamics(&mut q, &mut v)?
        .langevin(0.5, 2.0)?
        .integrate(Baoab, 1.0 / 64.0, &mut heat)?;
    let kick = chain.impulses(&mut v, &mut jumps, 1.0 / 32.0, |word| {
        word.bit::<63>().select(1.0, -1.0)
    })?;
    let plan = manifest
        .program()
        .transition(step)
        .transition(kick)
        .retain(&energy)
        .retain(&initial)
        .prepare(&context)?;
    if cuda {
        assert_eq!(plan.provider(), "cuda-baoab-impulse");
    }

    let mut schema = plan.checkpoint_schema("driven-unit-chain", 1)?;
    schema.field("q", q.field())?;
    schema.field("v", v.field())?;
    chain.checkpoint_coupling(&mut schema, "coupling")?;
    heat.checkpoint(&mut schema, "bath.seed", "bath.next")?;
    jumps.checkpoint(&mut schema, "jump.seed", "jump.next")?;
    schema.initial("energy.initial", &initial)?;
    let archive = experiment.migration_schema(&schema, identity, "driven", 0, purposes)?;
    let start = || -> staged_physics::Result<_> {
        let mut inputs = Inputs::new();
        q.bind(&mut inputs, [1.0, 0.0, 0.0])?;
        v.bind(&mut inputs, [0.0; 3])?;
        chain.bind_coupling(&mut inputs, 0.25)?;
        heat.bind(&mut inputs, &experiment, "driven", 0, 0)?;
        jumps.bind(&mut inputs, &experiment, "driven", 0, 0)?;
        plan.instantiate(inputs)
    };
    let mut run = match args.as_slice() {
        [] => start()?,
        [mode] if mode == "reference" => start()?,
        [mode, path] if mode == "save" => {
            let mut run = start()?;
            run.execute_steps(19)?;
            let saved = archive.export(&run.checkpoint()?)?;
            let mut file = fs::File::create_new(path)?;
            file.write_all(&saved)?;
            file.sync_all()?;
            return Ok(());
        }
        [mode, path] if mode == "resume" => archive.import(&fs::read(path)?)?.into_run()?,
        _ => {
            return Err(
                "usage: langevin [--cuda] [reference | save NEW_PATH | resume PATH]".into(),
            );
        }
    };
    let remaining = 64_u64
        .checked_sub(run.completed_steps())
        .ok_or(Error::StepOverflow)?;
    run.execute_steps(remaining)?;
    assert_eq!(run.observe(heat.next_event())?, [64]);
    assert_eq!(run.observe(jumps.next_event())?, [64]);
    assert_eq!(run.observe(&initial)?, 0.625);
    if args.is_empty() {
        println!("provider {}", plan.provider());
        println!(
            "step {}  initial energy {}  current energy {}",
            run.completed_steps(),
            run.observe(&initial)?,
            run.observe(&energy)?
        );
        println!(
            "q {:?}\nv {:?}",
            run.observe(q.field())?,
            run.observe(v.field())?
        );
    } else {
        std::io::stdout()
            .lock()
            .write_all(&archive.export(&run.checkpoint()?)?)?;
    }
    Ok(())
}
