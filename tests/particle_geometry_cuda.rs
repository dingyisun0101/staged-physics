//! Device displacement, nearest images and distance before force evaluation.
#![cfg(feature = "cuda")]

use cudarc::{
    driver::{CudaContext, LaunchConfig, PushKernelArg},
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use staged_math::{CartesianSpace, DISTANCE_CUDA, GEOMETRY_CUDA, GeometryError};
use std::error::Error;

const PROBE: &str = r#"
extern "C" __global__ void image(const double* rows, unsigned n, double* out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double* row = rows + 6*i;
    const double* periods = row[4] == 0.0 ? nullptr : row + 4;
    double* result = out + 4*i;
    if (staged_geometry_v1::displacement<2>(row, row+2, periods, result)) {
        result[2] = staged_distance_v1::length<2>(result);
        result[3] = 1.0;
    } else {
        result[3] = 0.0;
    }
}
"#;

#[test]
#[ignore = "requires the CUDA driver and NVRTC"]
fn device_images_match_host_displacement_bits() -> Result<(), Box<dyn Error>> {
    let tiny = f64::from_bits(1);
    let small = f64::EPSILON / 8.0;
    let huge = f64::MAX;
    let mut rows = Vec::new();
    for (a, b, periods) in [
        ([-huge, 0.0], [huge, 2.0 * tiny], [8.0, 3.0 * tiny]),
        ([huge, -huge], [-huge, huge], [2.1, huge]),
        ([0.0, -0.0], [-0.0, 0.0], [2.0, 3.0]),
        ([-small, small], [1.0, 1.0], [2.0, 2.0]),
        (
            [-1.0_f64.next_down(), 1.0],
            [1.0, -1.0_f64.next_down()],
            [2.0, 2.0],
        ),
        ([0.5, 0.5], [9.5, 7.5], [10.0, 8.0]),
    ] {
        for p in [periods, [0.0; 2]] {
            rows.push([a[0], a[1], b[0], b[1], p[0], p[1]]);
            rows.push([b[0], b[1], a[0], a[1], p[0], p[1]]);
        }
    }
    for period in 1..=13 {
        for a in -12..=12 {
            for b in -12..=12 {
                rows.push([
                    f64::from(a),
                    f64::from(b),
                    f64::from(b),
                    f64::from(a),
                    f64::from(period),
                    f64::from(14 - period),
                ]);
            }
        }
    }
    let n = u32::try_from(rows.len())?;
    n.checked_mul(6).expect("offsets fit");
    let ctx = CudaContext::new(0)?;
    let (major, minor) = ctx.compute_capability()?;
    let module = ctx.load_module(compile_ptx_with_opts(
        format!("{GEOMETRY_CUDA}\n{DISTANCE_CUDA}\n{PROBE}"),
        CompileOptions {
            fmad: Some(false),
            prec_div: Some(true),
            ftz: Some(false),
            options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
            ..Default::default()
        },
    )?)?;
    let function = module.load_function("image")?;
    let stream = ctx.new_stream()?;
    let data = stream.clone_htod(rows.as_flattened())?;
    let mut results = stream.alloc_zeros::<f64>(rows.len() * 4)?;
    // SAFETY: Each checked lane reads six doubles and writes up to four
    // doubles to its own row. Launch and readback share a stream.
    #[allow(unsafe_code)]
    unsafe {
        stream
            .launch_builder(&function)
            .arg(&data)
            .arg(&n)
            .arg(&mut results)
            .launch(LaunchConfig::for_num_elems(n))?;
    }
    let results = stream.clone_dtoh(&results)?;
    stream.synchronize()?;
    for (&[x, y, u, v, p, q], result) in rows.iter().zip(results.as_chunks::<4>().0) {
        let space = if p == 0.0 {
            CartesianSpace::open()?
        } else {
            CartesianSpace::periodic([p, q])?
        };
        let (from, to) = ([x, y], [u, v]);
        let displacement = space.displacement(from, to);
        assert_eq!(result[3] == 1.0, displacement.is_ok());
        if let Ok(d) = displacement {
            assert_eq!(
                [result[0].to_bits(), result[1].to_bits()],
                d.map(f64::to_bits),
                "{from:?} to {to:?} in {space:?}"
            );
            let distance = match space.distance(from, to) {
                Ok(r) => r,
                Err(GeometryError::Overflow) => f64::INFINITY,
                Err(error) => return Err(error.into()),
            };
            assert_eq!(result[2].to_bits(), distance.to_bits());
        }
    }
    println!("compared {n} ordered displacements and their representable lengths");
    Ok(())
}
