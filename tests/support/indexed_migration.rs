//! Exercise live indexed draws on both sides of an actual device change.
//! Each field element stores its last 64 binary decisions and next logical step.
use super::{ITEMS, compile};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use staged_math::{
    compute::{
        Cpu, DeviceBlock, Error, ExecutionContext, Gpu, Inputs, Projection, Required, Result,
    },
    random::{ExperimentRng, NormalTransform, Purpose, Stream},
};
use std::sync::Arc;

const KERNEL: &str = r#"
using namespace staged_random_v1;
extern "C" __global__ void advance(U64 seed, unsigned n, U64 count, U64* history, U64* tick) {
    const unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= n) return;
    const U64 item = static_cast<U64>(n - 1 - lane);
    U64 bits = history[item], t = tick[item];
    for (U64 k = 0; k < count; ++k, ++t) {
        bits = (bits << 1) | (sample_0(seed,t,item,0ULL) >> 63);
    }
    history[item] = bits;
    tick[item] = t;
}
"#;

/// Bound test provider with two resident fields and an immutable resolved seed.
struct History {
    queue: Arc<CudaStream>,
    function: CudaFunction,
    bits: CudaSlice<u64>,
    tick: CudaSlice<u64>,
    seed: u64,
    max_tick: u64,
}

fn failure(error: impl std::fmt::Display) -> Error {
    Error::Provider(error.to_string())
}

impl DeviceBlock for History {
    fn advance(&mut self, steps: u64) -> Result<()> {
        let end = self
            .max_tick
            .checked_add(steps)
            .ok_or(Error::StepOverflow)?;
        // SAFETY: The factory checks both lengths. Each active thread owns
        // one distinct in-bounds slot of each buffer. Launch and completion
        // use the same stream with the scalar types specified by advance.
        #[allow(unsafe_code)]
        unsafe {
            self.queue
                .launch_builder(&self.function)
                .arg(&self.seed)
                .arg(&ITEMS)
                .arg(&steps)
                .arg(&mut self.bits)
                .arg(&mut self.tick)
                .launch(LaunchConfig::for_num_elems(ITEMS))
                .map_err(failure)?;
        }
        self.queue.synchronize().map_err(failure)?;
        self.max_tick = end;
        Ok(())
    }
}
type Create = Arc<dyn Fn(&[u64], &[u64], u64) -> Result<History> + Send + Sync>;

/// Compile once per preparation. Restart always creates fresh device buffers.
fn factory(source: &str, expected_seed: u64) -> Result<Create> {
    let ctx = CudaContext::new(0).map_err(failure)?;
    let ptx = compile(&ctx, &format!("{source}\n{KERNEL}")).map_err(failure)?;
    let function = ctx
        .load_module(ptx)
        .map_err(failure)?
        .load_function("advance")
        .map_err(failure)?;
    let n = usize::try_from(ITEMS).map_err(|_| Error::SizeOverflow)?;
    Ok(Arc::new(move |bits, tick, seed| {
        if bits.len() != n || tick.len() != n || seed != expected_seed {
            return Err(Error::IncompatibleProvider);
        }
        let queue = ctx.new_stream().map_err(failure)?;
        let device = History {
            bits: queue.clone_htod(bits).map_err(failure)?,
            tick: queue.clone_htod(tick).map_err(failure)?,
            max_tick: tick.iter().copied().max().ok_or(Error::LengthMismatch)?,
            queue,
            function: function.clone(),
            seed,
        };
        device.queue.synchronize().map_err(failure)?;
        Ok(device)
    }))
}

#[test]
#[ignore = "requires the CUDA driver, NVRTC and a GPU"]
fn indexed_decisions_continue_across_device_changes()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let coin = Purpose::named("history.coin").word(0);
    let normal = Purpose::named("history.host-only").standard_normal_f64(NormalTransform::Host);
    let e = ExperimentRng::splitmix64_v1(
        17,
        [Stream::independent("trial", 0)],
        [coin.purpose(), normal.purpose()],
    )?;
    let bound = e.bind("trial", 0, coin)?;
    let host = bound.host()?;
    let cuda = bound.cuda(0)?;
    let seed = cuda.seed();
    let n = usize::try_from(ITEMS)?;
    let mut bits = crate::resolved::manifest().field(staged_physics::compute::Counter, [n])?;
    let mut tick = crate::resolved::manifest().field(staged_physics::compute::Counter, [n])?;
    let key = crate::resolved::manifest().field(staged_physics::compute::Counter, [])?;
    let mut fields = crate::resolved::manifest().device::<History>("cuda-indexed", n, n * 16);
    let history = fields.state(&bits, [n], |g| g.queue.clone_dtoh(&g.bits).map_err(failure))?;
    let clock = fields.state(&tick, [n], |g| g.queue.clone_dtoh(&g.tick).map_err(failure))?;
    let input = fields.input(&key, [])?;
    let advance = crate::resolved::manifest()
        .simultaneous((&mut bits, &mut tick), |(mut x, mut t)| {
            x.update_pair_with(
                &mut t,
                "indexed decision",
                &key,
                move |(old, time), input, (next, clock)| {
                    if input[0] != seed {
                        return Err(Error::IncompatibleProvider);
                    }
                    for j in 0..old.len() {
                        let item = u64::try_from(j).map_err(|_| Error::SizeOverflow)?;
                        next[j] = (old[j] << 1) | (host.at(time[j]).sample(item, 0) >> 63);
                        clock[j] = time[j].checked_add(1).ok_or(Error::StepOverflow)?;
                    }
                    Ok(())
                },
            )
        })?
        .with_device_block(
            fields,
            move || factory(cuda.source(), seed),
            move |create, data| {
                create(data.get(&history)?, data.get(&clock)?, data.get(&input)?[0])
            },
        )?;
    let program = crate::resolved::manifest().program().transition(advance);
    let prepare = |device| -> Result<_> {
        let ctx = ExecutionContext::declare()
            .grant_gpu(Projection {
                cpu_ps: 10,
                gpu_ps: 1,
                cpu_fixed_ns: 0,
                gpu_fixed_ns: 0,
            })
            .select_device(Required(device));
        let plan = program.prepare(&ctx)?;
        let mut schema = plan.checkpoint_schema("indexed-history", 1)?;
        schema.field("bits", &bits)?;
        schema.field("next-step", &tick)?;
        schema.field("seed", &key)?;
        Ok((plan, schema))
    };
    let inputs = |initial| -> Result<_> {
        let mut data = Inputs::new();
        data.bind(&bits, vec![initial; n])?;
        data.bind(&tick, vec![0; n])?;
        data.bind_shaped(&key, [], [seed])?;
        Ok(data)
    };
    for (from, to) in [(Cpu, Gpu), (Gpu, Cpu)] {
        let (provider, start, one, batch, saved, uninterrupted) = {
            let (plan, schema) = prepare(from)?;
            let source = e.migration_schema(&schema, "top-bit-v1", "trial", 0, [coin.purpose()])?;
            let mut fixture = plan.instantiate(inputs(1)?)?;
            let start = source.export(&fixture.checkpoint()?)?;
            fixture.execute()?;
            let one = source.export(&fixture.checkpoint()?)?;
            fixture.execute_steps(31)?;
            let batch = source.export(&fixture.checkpoint()?)?;
            drop(fixture);
            let mut run = plan.instantiate(inputs(0)?)?;
            run.execute_steps(19)?;
            let saved = source.export(&run.checkpoint()?)?;
            run.execute_steps(45)?;
            (
                source.provider(),
                start,
                one,
                batch,
                saved,
                run.observe(&bits)?,
            )
        };
        let replay = ExperimentRng::restore(&e.record())?;
        let (_, schema) = prepare(to)?;
        if to == Gpu {
            assert!(matches!(
                replay.migration_schema(&schema, "top-bit-v1", "trial", 0, [normal.purpose()]),
                Err(Error::IncompatibleCheckpoint)
            ));
        }
        let target =
            replay.migration_schema(&schema, "top-bit-v1", "trial", 0, [coin.purpose()])?;
        let route = target.qualify_from(provider, &start, &[(1, &one), (31, &batch)])?;
        let mut run = route.import(&saved)?.into_run()?;
        assert_eq!(run.observe(&tick)?, vec![19; n]);
        run.execute_steps(45)?;
        assert_eq!(run.completed_steps(), 64);
        assert_eq!(run.observe(&tick)?, vec![64; n]);
        assert_eq!(run.observe(&bits)?, uninterrupted);
        for (j, actual) in uninterrupted.iter().enumerate() {
            let item = u64::try_from(j)?;
            let expected = (0..64).fold(0_u64, |value, t| {
                (value << 1) | (host.at(t).sample(item, 0) >> 63)
            });
            assert_eq!(*actual, expected);
        }
    }
    Ok(())
}
