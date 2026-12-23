//! Verify the public math CUDA source with the physics provider's driver.
//! Run explicitly on a CUDA host. No stochastic law is added to the spring chain.
#![cfg(feature = "cuda")]

use cudarc::{
    driver::{CudaContext, LaunchConfig, PushKernelArg},
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use staged_math::random::{ExperimentRng, INDEXED_CUDA, IndexedRng, Purpose, Stream};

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

#[test]
#[ignore = "requires the CUDA driver, NVRTC and a GPU"]
fn indexed_replay_across_launch_shapes() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let (major, minor) = ctx.compute_capability()?;
    let module = ctx.load_module(compile_ptx_with_opts(
        format!("{INDEXED_CUDA}\n{PROBE}"),
        CompileOptions {
            fmad: Some(false),
            prec_div: Some(true),
            ftz: Some(false),
            options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
            ..Default::default()
        },
    )?)?;
    let function = module.load_function("sample")?;
    let queue = ctx.new_stream()?;
    let experiment = ExperimentRng::splitmix64_v1(
        17,
        [
            Stream::independent("a", 0),
            Stream::paired("b", 1, "comparison"),
            Stream::paired("c", 1, "comparison"),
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
