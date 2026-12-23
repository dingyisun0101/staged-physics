//! Compare resident spring evolution on CPU and under automatic mixed placement.
use staged_physics::prelude::*;
use std::{error::Error as StdError, io, time::Instant};

struct Sample {
    positions: Vec<f32>,
    velocities: Vec<f32>,
    launches: u64,
    uploads: u64,
    upload_bytes: u64,
    downloads: u64,
}

fn model(particles: usize, columns: usize) -> Result<LinearSpringNetwork> {
    let mut weights = vec![0.0_f32; particles * particles];
    for i in 0..particles {
        for j in 0..i {
            let weight = (1 + (i * 17 + j * 31) % 8) as f32 / (8 * particles) as f32;
            weights[i * particles + j] = weight;
            weights[j * particles + i] = weight;
        }
    }
    let mut model = LinearSpringNetwork::declare(
        Axis::with_length(particles)?.with_name("particle")?,
        Axis::with_length(columns)?.with_name("component")?,
        weights,
        0.125,
    )?;
    let positions: Vec<_> = (0..particles * columns)
        .map(|index| ((index * 17 + index / columns) % 127) as f32 / 64.0 - 1.0)
        .collect();
    model.with_positions(positions)?;
    model.with_velocities(zeros())?;
    Ok(model)
}

fn sample(
    model: &LinearSpringNetwork,
    plan: &UpdatePlan,
    steps: usize,
    label: &str,
    gpu_budget: Option<usize>,
) -> Result<Sample> {
    let start = Instant::now();
    let context = match gpu_budget {
        Some(bytes) => ExecutionContext::builder()
            .mode(ExecutionMode::Mixed)
            .gpu_memory_limit_bytes(bytes)
            .require_gpu()
            .build()?,
        None => ExecutionContext::cpu()?,
    };
    let initialized = Instant::now();
    let prepared = plan.prepare(&context)?;
    let mut run = prepared.instantiate()?;
    let ready = Instant::now();
    for _ in 0..steps {
        run.execute()?;
    }
    let positions = run
        .observe(model.positions())?
        .native_values::<f32>()?
        .to_vec();
    let velocities = run
        .observe(model.velocities())?
        .native_values::<f32>()?
        .to_vec();
    let finished = Instant::now();
    let report = context.report();
    println!(
        "{label} mode={:?} context_s={:.6} prepare_s={:.6} evolve_and_observe_s={:.6} total_s={:.6} gpu_launches={} uploads={} upload_bytes={} downloads={} download_bytes={}",
        report.mode,
        (initialized - start).as_secs_f64(),
        (ready - initialized).as_secs_f64(),
        (finished - ready).as_secs_f64(),
        (finished - start).as_secs_f64(),
        report.gpu_launches,
        report.transfers.uploads,
        report.transfers.upload_bytes,
        report.transfers.downloads,
        report.transfers.download_bytes,
    );
    Ok(Sample {
        positions,
        velocities,
        launches: report.gpu_launches,
        uploads: report.transfers.uploads,
        upload_bytes: report.transfers.upload_bytes,
        downloads: report.transfers.downloads,
    })
}

fn max_difference(reference: &[f32], measured: &[f32]) -> f32 {
    assert_eq!(reference.len(), measured.len());
    reference.iter().zip(measured).fold(0.0_f32, |max, (a, b)| {
        assert!(
            a.is_finite() && b.is_finite(),
            "spring state must be finite"
        );
        max.max((a - b).abs())
    })
}

fn main() -> std::result::Result<(), Box<dyn StdError>> {
    let mut args = std::env::args().skip(1);
    let gpu_budget = args
        .next()
        .map(|bytes| bytes.parse::<usize>())
        .transpose()?;
    let repetitions = args
        .next()
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(3);
    if args.next().is_some() || repetitions == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: automatic_springs [gpu_budget_bytes [repetitions]]",
        )
        .into());
    }
    for (particles, columns, expect_cuda) in [(16, 8, false), (2048, 256, true)] {
        if expect_cuda && gpu_budget.is_none() {
            continue;
        }
        let model = model(particles, columns)?;
        let plan = model.evolution()?;
        let steps = 6;
        for trial in 0..repetitions {
            let label = format!(
                "particles={particles} columns={columns} steps={steps} trial={}",
                trial + 1
            );
            let (cpu, mixed) = if trial % 2 == 0 {
                let cpu = sample(&model, &plan, steps, &label, None)?;
                let mixed = gpu_budget
                    .map(|bytes| sample(&model, &plan, steps, &label, Some(bytes)))
                    .transpose()?;
                (cpu, mixed)
            } else {
                let mixed = gpu_budget
                    .map(|bytes| sample(&model, &plan, steps, &label, Some(bytes)))
                    .transpose()?;
                let cpu = sample(&model, &plan, steps, &label, None)?;
                (cpu, mixed)
            };
            assert_eq!(cpu.launches, 0);
            if let Some(mixed) = mixed {
                let position_error = max_difference(&cpu.positions, &mixed.positions);
                let velocity_error = max_difference(&cpu.velocities, &mixed.velocities);
                println!(
                    "{label} max_position_error={position_error:e} max_velocity_error={velocity_error:e}"
                );
                assert!(position_error <= 2.0e-5 && velocity_error <= 2.0e-5);
                if expect_cuda {
                    assert!(mixed.launches > 0 && mixed.uploads > 0 && mixed.downloads > 0);
                    let coefficient_bytes = (particles * particles * size_of::<f32>()) as u64;
                    assert!(
                        mixed.upload_bytes < 2 * coefficient_bytes,
                        "this run should reuse the device copy of its spring coefficients"
                    );
                } else {
                    assert_eq!((mixed.launches, mixed.uploads, mixed.downloads), (0, 0, 0));
                }
            }
        }
    }
    Ok(())
}
