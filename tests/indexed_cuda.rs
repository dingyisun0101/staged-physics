//! Verify the public math CUDA source with the physics provider's driver.
//! Run explicitly on a CUDA host.
#![cfg(feature = "cuda")]

use cudarc::{
    driver::{CudaContext, LaunchConfig, PushKernelArg},
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use staged_math::random::{
    ExperimentRng, INDEXED_CUDA, IndexedRng, NormalTransform, Purpose, RandomError, Stream,
};

#[path = "support/baoab_cuda.rs"]
mod baoab;
#[path = "support/impulse_cuda.rs"]
mod impulse;
#[path = "support/indexed_migration.rs"]
mod migration;

const ITEMS: u32 = 1027;
const WIDTH: usize = 8;

// Store words and floating-point bit patterns in a common u64 buffer. The last
// slot records the entire sequence of 64 binary decisions for one global item.
const PROBE: &str = r#"
using namespace staged_random_v1;
extern "C" __global__ void sample(U64 seed, U64 purpose, unsigned n, unsigned reverse, U64* out) {
    const unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= n) return;
    const unsigned item = reverse ? n - 1 - lane : lane;
    const U64 step = item % 3 == 0 ? ~0ULL : item % 3;
    const U64 draw = item % 2 ? ~0ULL : 0ULL;
    const Event e = at(seed, step, purpose).event(item, item % 7);
    const U64 bounds[] = {0, 1, 3, 127, (1ULL << 63) + 1, ~0ULL};
    U64 index = ~0ULL;
    const IndexStatus status = e.uniform_index(bounds[item % 6], index);
    U64 decisions = 0;
    for (U64 t = 0; t < 64; ++t) {
        const auto coin = at(seed, t, purpose).event(item, 8);
        decisions = (decisions << 1) | (coin.word(0) >> 63);
    }
    U64* row = out + item * 8;
    row[0] = e.word(draw);
    row[1] = __float_as_uint(e.unit_f32(draw));
    row[2] = static_cast<U64>(__double_as_longlong(e.unit_f64(draw)));
    row[3] = index;
    row[4] = static_cast<U64>(status);
    row[5] = __float_as_uint(e.standard_normal_f32());
    row[6] = static_cast<U64>(__double_as_longlong(e.standard_normal_f64()));
    row[7] = decisions;
}
"#;

fn compile(
    ctx: &CudaContext,
    source: &str,
) -> Result<cudarc::nvrtc::Ptx, Box<dyn std::error::Error>> {
    let (major, minor) = ctx.compute_capability()?;
    Ok(compile_ptx_with_opts(
        format!("{INDEXED_CUDA}\n{source}"),
        CompileOptions {
            fmad: Some(false),
            prec_div: Some(true),
            ftz: Some(false),
            options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
            ..Default::default()
        },
    )?)
}

#[test]
#[ignore = "requires the CUDA driver, NVRTC and a GPU"]
fn indexed_replay_across_launch_shapes() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let module = ctx.load_module(compile(&ctx, PROBE)?)?;
    let function = module.load_function("sample")?;
    let queue = ctx.new_stream()?;
    let experiment = ExperimentRng::splitmix64_v1(
        17,
        [
            Stream::independent("a", 0),
            Stream::independent("b", 1),
            Stream::independent("c", 1),
        ],
        [Purpose::named("test.force.v1")],
    )?;
    let purpose = experiment.purpose("test.force.v1")?;
    let mut different = [0_usize; 2];
    let (mut max32, mut max64) = (0_f32, 0_f64);
    for rng in [
        IndexedRng::splitmix64_v1(0),
        IndexedRng::splitmix64_v1(u64::MAX),
        experiment.stream("a", 0)?,
        experiment.stream("b", 1)?,
        experiment.stream("c", 1)?,
    ] {
        let seed = rng.seed();
        let mut reference = None;
        for (threads, reverse) in [(128, 0_u32), (256, 1_u32)] {
            let mut buffer = queue.alloc_zeros::<u64>(usize::try_from(ITEMS)? * WIDTH)?;
            let launch = LaunchConfig {
                grid_dim: (ITEMS.div_ceil(threads), 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: The four scalar types and one output pointer match sample.
            // Each active lane owns eight distinct u64 slots within the buffer.
            // Launch and synchronized readback share the same CUDA stream.
            #[allow(unsafe_code)]
            unsafe {
                queue
                    .launch_builder(&function)
                    .arg(&seed)
                    .arg(&purpose)
                    .arg(&ITEMS)
                    .arg(&reverse)
                    .arg(&mut buffer)
                    .launch(launch)?;
            }
            let result = queue.clone_dtoh(&buffer)?;
            if let Some(previous) = &reference {
                assert_eq!(&result, previous);
                continue;
            }
            for (item, row) in result.as_chunks::<WIDTH>().0.iter().enumerate() {
                let bound = [0, 1, 3, 127, (1_u64 << 63) + 1, u64::MAX][item % 6];
                let i = u64::try_from(item)?;
                let step = if i % 3 == 0 { u64::MAX } else { i % 3 };
                let draw = if i % 2 == 0 { 0 } else { u64::MAX };
                let event = rng.at(step, purpose).event(i, i % 7);
                assert_eq!(row[0], event.word(draw));
                assert_eq!(row[1], u64::from(event.unit_f32(draw).to_bits()));
                assert_eq!(row[2], event.unit_f64(draw).to_bits());
                assert_eq!(row[3], event.uniform_index(bound)?.unwrap_or(u64::MAX));
                assert_eq!(row[4], u64::from(bound == 0));
                let single = u32::try_from(row[5])?;
                // Compare the transform separately. Limit cross-device error
                // to 16 machine epsilons with a unit absolute scale near zero.
                let cpu32 = event.standard_normal_f32();
                let cpu64 = event.standard_normal_f64();
                let gpu32 = f32::from_bits(single);
                let gpu64 = f64::from_bits(row[6]);
                assert!((gpu32 - cpu32).abs() <= 16.0 * f32::EPSILON * cpu32.abs().max(1.0));
                assert!((gpu64 - cpu64).abs() <= 16.0 * f64::EPSILON * cpu64.abs().max(1.0));
                max32 = max32.max((gpu32 - cpu32).abs());
                max64 = max64.max((gpu64 - cpu64).abs());
                different[0] += usize::from(single != cpu32.to_bits());
                different[1] += usize::from(row[6] != cpu64.to_bits());
                let decisions = (0..64).fold(0_u64, |history, t| {
                    (history << 1) | (rng.at(t, purpose).event(i, 8).word(0) >> 63)
                });
                assert_eq!(row[7], decisions);
            }
            reference = Some(result);
        }
    }
    println!(
        "CPU/CUDA normal bit differences across five sets of {ITEMS} events (f32, f64) {different:?}"
    );
    println!("Maximum absolute normal differences (f32, f64) {max32:e}, {max64:e}");
    Ok(())
}

// A provider can generate inputs inline or read already sampled values.
// The host normal is delivered as f64. No native device transform is used for it.
const PAIRED: &str = r#"
using namespace staged_random_v1;
extern "C" __global__ void paired(U64 seed, unsigned n, unsigned reverse,
                                   const double* host, U64* out) {
    const unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= n) return;
    const U64 item = static_cast<U64>(reverse ? n - 1 - lane : lane);
    const U64 component = item % 7;
    U64* row = out + item * 8;
    row[0] = sample_0(seed,12,item,component);
    row[1] = __float_as_uint(sample_1(seed,12,item,component));
    row[2] = static_cast<U64>(__double_as_longlong(sample_2(seed,12,item,component)));
    U64 index = ~0ULL;
    const IndexStatus status = sample_3(seed,12,item,component,index);
    row[3] = index;
    row[4] = static_cast<U64>(status);
    row[5] = __float_as_uint(sample_4(seed,12,item,component));
    row[6] = static_cast<U64>(__double_as_longlong(sample_5(seed,12,item,component)));
    row[7] = static_cast<U64>(__double_as_longlong(host[item]));
    // Independently address both declared purposes. Equal but misbound
    // wrappers must fail even if the two cases use the same wrong function.
    const auto a = at(seed,12,72).event(item,component).standard_normal_f32();
    const auto b = at(seed,12,73).event(item,component).standard_normal_f64();
    if (row[5] != __float_as_uint(a) || row[6] != static_cast<U64>(__double_as_longlong(b)))
        row[4] = ~0ULL;
}
"#;

#[test]
#[ignore = "requires the CUDA driver, NVRTC and a GPU"]
fn paired_cases_preserve_all_final_sample_bits() -> Result<(), Box<dyn std::error::Error>> {
    use staged_math::compute::{Automatic, Cpu, Gpu, Required};
    let word = Purpose::named("raw").word(u64::MAX);
    let single = Purpose::named("single").unit_f32(2);
    let double = Purpose::named("double").unit_f64(3);
    let index = Purpose::fixed("choice", 71).uniform_index((1_u64 << 63) + 1);
    let gpu32 = Purpose::fixed("bath32", 72).standard_normal_f32(NormalTransform::Cuda);
    let gpu64 = Purpose::fixed("bath64", 73).standard_normal_f64(NormalTransform::Cuda);
    let host = Purpose::named("transfer").standard_normal_f64(NormalTransform::Host);
    let experiment = ExperimentRng::splitmix64_v1(
        17,
        [
            Stream::independent("a", 0),
            Stream::paired("b", 1, "comparison"),
            Stream::paired("c", 1, "comparison"),
        ],
        [
            word.purpose(),
            single.purpose(),
            double.purpose(),
            index.purpose(),
            gpu32.purpose(),
            gpu64.purpose(),
            host.purpose(),
        ],
    )?;
    let replay = ExperimentRng::restore(&experiment.record())?;
    let cpu = experiment.bind("b", 1, host)?;
    assert_eq!(cpu.placement()?, Required(Cpu));
    assert!(matches!(
        cpu.cuda(0),
        Err(RandomError::IncompatiblePlacement)
    ));
    let gpu = experiment.bind("c", 1, gpu64)?;
    assert_eq!(gpu.placement()?, Required(Gpu));
    assert!(matches!(
        gpu.host(),
        Err(RandomError::IncompatiblePlacement)
    ));
    assert_eq!(experiment.bind("b", 1, index)?.placement()?, Automatic);
    assert_eq!(experiment.bind("a", 0, host)?.placement()?, Automatic);
    experiment.bind("a", 0, host)?.cuda(0)?;
    experiment.bind("a", 0, gpu64)?.host()?;

    let functions = |exp: &ExperimentRng, case: &str| -> Result<_, RandomError> {
        let samples = [
            exp.bind(case, 1, word)?.cuda(0)?,
            exp.bind(case, 1, single)?.cuda(1)?,
            exp.bind(case, 1, double)?.cuda(2)?,
            exp.bind(case, 1, index)?.cuda(3)?,
            exp.bind(case, 1, gpu32)?.cuda(4)?,
            exp.bind(case, 1, gpu64)?.cuda(5)?,
        ];
        let seed = samples[0].seed();
        assert!(samples.iter().all(|s| s.seed() == seed));
        let mut source = String::new();
        for sample in samples {
            source.push_str(sample.source());
        }
        source.push_str(PAIRED);
        Ok((source, seed))
    };
    let (source, seed_b) = functions(&experiment, "b")?;
    let (other, seed_c) = functions(&replay, "c")?;
    assert_eq!(source, other);
    assert_eq!(seed_b, seed_c);
    let ctx = CudaContext::new(0)?;
    let module = ctx.load_module(compile(&ctx, &source)?)?;
    let function = module.load_function("paired")?;
    let queue = ctx.new_stream()?;
    let count = usize::try_from(ITEMS)?;
    let mut reference = None;
    for (e, case, seed, threads, reverse) in [
        (&experiment, "b", seed_b, 128, 0_u32),
        (&replay, "c", seed_c, 256, 1_u32),
    ] {
        let host_step = e.bind(case, 1, host)?.host()?.at(12);
        let inputs: Vec<_> = (0..u64::from(ITEMS))
            .map(|i| host_step.sample(i, i % 7))
            .collect();
        let device = queue.clone_htod(&inputs)?;
        let mut buffer = queue.alloc_zeros::<u64>(count * WIDTH)?;
        let launch = LaunchConfig {
            grid_dim: (ITEMS.div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Argument order and types match paired. Each active lane reads
        // one in-bounds f64 and owns eight distinct u64s. All buffers remain
        // live through synchronized readback on the same stream.
        #[allow(unsafe_code)]
        unsafe {
            queue
                .launch_builder(&function)
                .arg(&seed)
                .arg(&ITEMS)
                .arg(&reverse)
                .arg(&device)
                .arg(&mut buffer)
                .launch(launch)?;
        }
        let rows = queue.clone_dtoh(&buffer)?;
        let raw = e.bind(case, 1, word)?.host()?.at(12);
        let f = e.bind(case, 1, single)?.host()?.at(12);
        let d = e.bind(case, 1, double)?.host()?.at(12);
        let pick = e.bind(case, 1, index)?.host()?.at(12);
        for (j, row) in rows.as_chunks::<WIDTH>().0.iter().enumerate() {
            let i = u64::try_from(j)?;
            let c = i % 7;
            assert_eq!(row[0], raw.sample(i, c));
            assert_eq!(row[1], u64::from(f.sample(i, c).to_bits()));
            assert_eq!(row[2], d.sample(i, c).to_bits());
            assert_eq!(row[4], 0);
            assert_eq!(Some(row[3]), pick.sample(i, c)?);
            assert!(f32::from_bits(u32::try_from(row[5])?).is_finite());
            assert!(f64::from_bits(row[6]).is_finite());
            assert_eq!(row[7], inputs[j].to_bits());
        }
        if let Some(previous) = reference {
            assert_eq!(rows, previous);
        }
        reference = Some(rows);
    }
    println!("Identical paired sample bits for {ITEMS} events across both launches");
    Ok(())
}

#[cfg(feature = "state")]
#[path = "support/manifest.rs"]
mod resolved;
