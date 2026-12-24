//! Verify Cartesian distance v1 and device-side cutoff decisions. No
//! particle provider or state migration is required to check this primitive.
#![cfg(feature = "cuda")]

use cudarc::{
    driver::{CudaContext, LaunchConfig, PushKernelArg},
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use staged_math::{
    CartesianSpace, DISTANCE_CUDA, DISTANCE_VERSION, GeometryError, PairMode, PairWorkspace,
};
use std::{error::Error, process::Command};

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
extern "C" __global__ void lengths(const double* delta, const double* radii,
        unsigned count, double* distance, unsigned* hit) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const double r = staged_distance_v1::length<DIM>(delta + DIM * i);
    distance[i] = r;
    unsigned mask = 0u;
    for (unsigned j = 0; j < 3; ++j) {
        if (r <= radii[3*i+j]) mask |= 1u << j;
    }
    hit[i] = mask;
}
"#;

#[test]
#[ignore = "requires the CUDA driver and NVRTC"]
fn compare_inclusive_cutoffs() -> Result<(), Box<dyn Error>> {
    let mut points = Vec::new();
    let mut expected = Vec::new();
    for x in 1..=64 {
        for y in 1..=64 {
            points.push([f64::from(x), f64::from(y)]);
            expected.push(reference(x, y));
        }
    }
    check(&points, &expected)
}

#[test]
#[ignore = "requires python3, the CUDA driver and NVRTC"]
fn compare_full_exponent_range() -> Result<(), Box<dyn Error>> {
    let reference = Command::new("python3")
        .arg("verification/w04/distance_reference.py")
        .output()?;
    assert!(
        reference.status.success(),
        "{}",
        String::from_utf8_lossy(&reference.stderr)
    );
    let mut points = Vec::new();
    let mut expected = Vec::new();
    for line in std::str::from_utf8(&reference.stdout)?.lines() {
        let row = line
            .split_whitespace()
            .map(|s| u64::from_str_radix(s, 16).map(f64::from_bits))
            .collect::<Result<Vec<_>, _>>()?;
        let [x, y, z, r] = row[..] else {
            panic!("invalid reference row")
        };
        points.push([x, y, z]);
        expected.push(r);
    }
    assert_eq!(points.len(), 18 + 2047 * 5);
    check(&points, &expected)
}

fn check<const D: usize>(points: &[[f64; D]], expected: &[f64]) -> Result<(), Box<dyn Error>> {
    assert_eq!(DISTANCE_VERSION, "cartesian-distance-v1");
    assert_eq!(points.len(), expected.len());
    let space = CartesianSpace::<D>::open()?;
    let radii: Vec<_> = expected
        .iter()
        .map(|&r| {
            let r = r.min(f64::MAX);
            [r.next_down().max(0.0), r, r.next_up().min(f64::MAX)]
        })
        .collect();
    let count = u32::try_from(points.len())?;
    count.checked_mul(3).expect("device offsets fit");
    let ctx = CudaContext::new(0)?;
    let (major, minor) = ctx.compute_capability()?;
    let module = ctx.load_module(compile_ptx_with_opts(
        format!("{DISTANCE_CUDA}\n#define DIM {D}\n{SOURCE}"),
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
        // SAFETY: Each lane in range reads its D coordinates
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
    let mut work = PairWorkspace::new(2)?;
    for i in 0..points.len() {
        let pair = [[0.0; D], points[i]];
        let r = expected[i];
        let host = space.distance(pair[0], pair[1]);
        assert_eq!(
            host,
            if r.is_infinite() {
                Err(GeometryError::Overflow)
            } else {
                Ok(r)
            },
            "host point {:?}",
            points[i]
        );
        assert_eq!(
            lengths[i].to_bits(),
            r.to_bits(),
            "device point {:?}",
            points[i]
        );
        for (j, radius) in radii[i].into_iter().enumerate() {
            let view = space.neighbors(&pair, radius)?;
            let direct = view.pairs(PairMode::Unordered).next();
            let indexed = view.indexed_pairs(PairMode::Unordered, &mut work)?.next();
            assert_eq!(direct, indexed);
            let expected_hit = r <= radius;
            assert_eq!(direct.is_some(), expected_hit);
            assert_eq!(
                masks[i] & (1 << j) != 0,
                expected_hit,
                "device point {:?}, radius {radius}",
                points[i]
            );
        }
    }
    println!(
        "{DISTANCE_VERSION} compute_{major}{minor} D={D} distances={count} cutoffs={} mismatches=0",
        3 * count
    );
    Ok(())
}
