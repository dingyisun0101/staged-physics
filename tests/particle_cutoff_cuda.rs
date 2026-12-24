//! Diagnose whether platform hypot implementations are interchangeable
//! at an inclusive cutoff. This diagnostic does not register a provider.
#![cfg(feature = "cuda")]

use cudarc::{
    driver::{CudaContext, LaunchConfig, PushKernelArg},
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use staged_physics::math::{CartesianSpace, PairMode};

// Round sqrt(x²+y²) using integers only. The scaled radicand fits 106
// bits. For integer N and q=floor(sqrt(N)), N>(q+1/2)² iff N-q²>q.
fn reference(x: u32, y: u32) -> f64 {
    assert!((1..=64).contains(&x) && (1..=64).contains(&y));
    let squared = x * x + y * y;
    let exponent = squared.ilog2() / 2;
    let n = u128::from(squared) << (2 * (52 - exponent));
    let q = n.isqrt();
    let nearest = q + u128::from(n - q * q > q);
    // The significand includes the implicit leading one.
    let bits = (u64::from(1022 + exponent) << 52) + u64::try_from(nearest).unwrap();
    f64::from_bits(bits)
}

#[test]
fn small_integer_reference() {
    assert_eq!(reference(3, 4), 5.0);
    assert_eq!(reference(1, 5).to_bits(), 0x4014_6565_5f12_2ff6);
    for x in 1..=64 {
        for y in 1..=64 {
            // In this restricted range the integer sum is exact in binary64.
            assert_eq!(reference(x, y), f64::from(x * x + y * y).sqrt());
        }
    }
}

const SOURCE: &str = r#"
extern "C" __global__ void lengths(const double* xy, const double* radii,
        unsigned count, double* distance, unsigned* hit) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const double r = hypot(hypot(0.0, xy[2*i]), xy[2*i+1]);
    distance[i] = r;
    unsigned mask = 0u;
    for (unsigned j = 0; j < 3; ++j) {
        if (r <= radii[3*i+j]) mask |= 1u << j;
    }
    hit[i] = mask;
}
"#;

#[test]
#[ignore = "requires CUDA and NVRTC, reports local library differences"]
fn compare_inclusive_cutoffs() -> Result<(), Box<dyn std::error::Error>> {
    let space = CartesianSpace::<2>::open()?;
    let mut points = Vec::new();
    let mut radii = Vec::new();
    for x in 1..=64 {
        for y in 1..=64 {
            points.push([f64::from(x), f64::from(y)]);
            let r = reference(x, y);
            radii.push([r.next_down(), r, r.next_up()]);
        }
    }
    let count = u32::try_from(points.len())?;
    let ctx = CudaContext::new(0)?;
    let (major, minor) = ctx.compute_capability()?;
    let module = ctx.load_module(compile_ptx_with_opts(
        SOURCE,
        CompileOptions {
            fmad: Some(false),
            prec_div: Some(true),
            ftz: Some(false),
            options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
            ..Default::default()
        },
    )?)?;
    let function = module.load_function("lengths")?;
    let stream = ctx.new_stream()?;
    let xy = stream.clone_htod(points.as_flattened())?;
    let limits = stream.clone_htod(radii.as_flattened())?;
    let launch = |threads| -> Result<_, Box<dyn std::error::Error>> {
        let mut buffer = stream.alloc_zeros::<f64>(points.len())?;
        let mut hits = stream.alloc_zeros::<u32>(points.len())?;
        // SAFETY: Each of the 4096 lanes in range reads its two coordinates
        // and three radii and writes one double and one unsigned integer.
        // All transfers and the launch use one stream.
        #[allow(unsafe_code)]
        unsafe {
            stream
                .launch_builder(&function)
                .arg(&xy)
                .arg(&limits)
                .arg(&count)
                .arg(&mut buffer)
                .arg(&mut hits)
                .launch(LaunchConfig {
                    grid_dim: (count.div_ceil(threads), 1, 1),
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        let result = (stream.clone_dtoh(&buffer)?, stream.clone_dtoh(&hits)?);
        stream.synchronize()?;
        Ok(result)
    };
    let first = launch(128)?;
    assert_eq!(first, launch(256)?);
    let (lengths, masks) = first;
    let mut differences = [0_usize; 3];
    let mut native_rounding = 0;
    let mut cuda_rounding = 0;
    let mut different_distances = 0;
    for i in 0..points.len() {
        let pair = [[0.0; 2], points[i]];
        let cpu = space.distance(pair[0], pair[1])?;
        let gpu = lengths[i];
        let rounded = radii[i][1];
        native_rounding += usize::from(cpu != rounded);
        cuda_rounding += usize::from(gpu != rounded);
        different_distances += usize::from(cpu != gpu);
        assert!(gpu.is_finite() && gpu > 0.0);
        for (j, radius) in radii[i].into_iter().enumerate() {
            let host_hit = space
                .neighbors(&pair, radius)?
                .pairs(PairMode::Unordered)
                .next()
                .is_some();
            let device_hit = masks[i] & (1 << j) != 0;
            assert_eq!(host_hit, cpu <= radius);
            assert_eq!(device_hit, gpu <= radius);
            differences[j] += usize::from(host_hit != device_hit);
            if points[i] == [1.0, 5.0] && j == 1 {
                println!(
                    "(1,5) cpu={:#x} cuda={:#x} radius={radius:?} host_hit={host_hit} device_hit={device_hit}",
                    cpu.to_bits(),
                    gpu.to_bits()
                );
            }
        }
    }
    println!(
        "compute_{major}{minor} points={count} different_distances={different_distances} different_cutoffs={differences:?} cpu_vs_reference={native_rounding} cuda_vs_reference={cuda_rounding}"
    );
    Ok(())
}
