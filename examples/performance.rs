//! Opt-in bounded operation measurements. Run only under the resource limiter.
//! This is qualification tooling, not a recommended application lifecycle.
use num_traits::{Float, NumCast};
use staged_physics::{
    math::{domain::Real, scalar::Representation},
    prelude::*,
};
use std::{hint::black_box, time::Instant};

fn number<R: NumCast>(value: f64) -> R {
    NumCast::from(value).expect("bounded benchmark constant")
}
fn scalar<R: Representation>(value: R) -> Result<Scalar> {
    let mut scalar = Scalar::declare()?.with_representation::<R>()?;
    scalar.with_initializer(value)?;
    Ok(scalar)
}
fn endpoints(count: usize) -> staged_physics::math::initialization::Initializer {
    let values = (0..count.saturating_sub(1)).flat_map(|first| [first, first + 1]);
    if count <= 256 {
        values.map(|value| value as u8).collect::<Vec<_>>().into()
    } else {
        values.map(|value| value as u16).collect::<Vec<_>>().into()
    }
}
fn particles<R: Representation<Domain = Real> + Float>(
    count: usize,
) -> Result<(Particles, SpringNetwork)> {
    let mut particles = Particles::declare(Axis::with_length(count)?, Axis::with_length(1)?)?
        .with_representation::<R>()?;
    particles.positions_mut().with_initializer(
        (0..count)
            .map(|i| number::<R>(i as f64))
            .collect::<Vec<_>>(),
    )?;
    particles
        .velocities_mut()
        .with_initializer(vec![number::<R>(0.01); count])?;
    particles
        .accelerations_mut()
        .with_initializer(vec![number::<R>(0.0); count])?;
    particles
        .inverse_masses_mut()
        .with_initializer(vec![number::<R>(1.0); count])?;
    particles.alive_mut().with_initializer(vec![true; count])?;
    particles.rigid_mut().with_initializer(vec![false; count])?;
    let mut springs = SpringNetwork::declare(
        particles.particle_axis().clone(),
        Axis::with_length(count.saturating_sub(1))?,
    )?;
    springs
        .endpoint_ordinals_mut()
        .with_initializer(endpoints(count))?;
    springs
        .stiffness_mut()
        .with_initializer(vec![number::<R>(1.0); count.saturating_sub(1)])?;
    springs
        .rest_length_mut()
        .with_initializer(vec![number::<R>(1.0); count.saturating_sub(1)])?;
    springs
        .active_mut()
        .with_initializer(vec![true; count.saturating_sub(1)])?;
    springs
        .structural_mut()
        .with_initializer(vec![false; count.saturating_sub(1)])?;
    springs
        .window_mut()
        .with_initializer(vec![false; count.saturating_sub(1)])?;
    springs
        .minimum_mut()
        .with_initializer(vec![number::<R>(0.0); count.saturating_sub(1)])?;
    springs
        .maximum_mut()
        .with_initializer(vec![number::<R>(0.0); count.saturating_sub(1)])?;
    Ok((particles, springs))
}
fn particle_program<R: Representation<Domain = Real> + Float>(
    count: usize,
    operation: &str,
) -> Result<UpdatePlan> {
    let (mut particles, mut springs) = particles::<R>(count)?;
    let step = scalar(number::<R>(0.000001))?;
    let update = match operation {
        "clear_acceleration" => clear_acceleration(&mut particles)?,
        "spring_acceleration" => {
            springs.accumulate_acceleration(&mut particles, ParticleSelection::Alive)?
        }
        "linear_drag" => linear_drag(
            &mut particles,
            &scalar(number::<R>(0.2))?,
            &scalar(number::<R>(0.99))?,
        )?,
        "explicit_euler" => Euler::declare(EulerScheme::Explicit).advance(&mut particles, &step)?,
        "semi_implicit_euler" => {
            Euler::declare(EulerScheme::SemiImplicit).advance(&mut particles, &step)?
        }
        "reflect" | "periodic" | "clamp" => {
            let condition = match operation {
                "reflect" => BoundaryCondition::Reflect,
                "periodic" => BoundaryCondition::Periodic,
                _ => BoundaryCondition::Clamp,
            };
            let mut boundary = BoxBoundary::declare(particles.component_axis().clone(), condition)?;
            boundary
                .minimum_mut()
                .with_initializer(vec![number::<R>(-1.0)])?;
            boundary
                .maximum_mut()
                .with_initializer(vec![number::<R>(count as f64 + 1.0)])?;
            boundary.enforce(&mut particles)?
        }
        "break_springs" | "heal_springs" => {
            let mut remodeling = SpringRemodeling::declare()?;
            if operation == "break_springs" {
                remodeling
                    .break_distance_mut()
                    .with_initializer(number::<R>(1.5))?;
                remodeling.break_springs(&particles, &mut springs)?
            } else {
                remodeling
                    .healing_radius_mut()
                    .with_initializer(number::<R>(1.01))?;
                remodeling
                    .healing_stiffness_mut()
                    .with_initializer(number::<R>(1.0))?;
                remodeling
                    .rest_length_scale_mut()
                    .with_initializer(number::<R>(1.0))?;
                remodeling.heal_springs(&particles, &mut springs)?
            }
        }
        "langevin" => {
            let random = IndexedRng::new(ResolvedRng::new(42, RngMethod::IndexedSplitMix64))?;
            let mut bath = LangevinThermostat::declare(random, 17)?;
            bath.friction_mut().with_initializer(number::<R>(0.2))?;
            bath.thermal_energy_mut()
                .with_initializer(number::<R>(0.1))?;
            bath.counter_mut().with_initializer(0_u64)?;
            bath.thermalize(&mut particles, &step)?
        }
        "kinetic_energy" | "kinetic_temperature" => {
            let mut value = scalar(number::<R>(0.0))?;
            let quantity = if operation == "kinetic_energy" {
                KineticQuantity::Energy
            } else {
                KineticQuantity::ThermalEnergy
            };
            KineticObservable::declare(&particles, ParticleSelection::Alive, quantity)
                .write_result_to(&mut value)?
        }
        "particle_transition" => {
            let mut clock = Clock::declare()?;
            clock.time_mut().with_initializer(number::<R>(0.0))?;
            clock.transitions_mut().with_initializer(0_u64)?;
            return ParticleDynamics::declare(EulerScheme::SemiImplicit).transition(
                &mut particles,
                &springs,
                None,
                &mut clock,
                &step,
            );
        }
        _ => unreachable!("explicit benchmark operation list"),
    };
    Ok(UpdatePlan::ordered((update,)))
}
fn graph_program<R: Representation<Domain = Real> + Float>(count: usize) -> Result<UpdatePlan> {
    let nodes = Axis::with_length(count)?;
    let mut graph =
        NeighborGraph::declare(nodes.clone(), (1..count).map(|i| [i as u64, i as u64 + 1]))?
            .with_representation::<R>()?;
    graph.with_initializer(vec![number::<R>(1.0); count.saturating_sub(1)])?;
    let mut active = Tensor::declare([nodes.clone()])?;
    active.with_initializer((0..count).map(|i| i % 2 == 0).collect::<Vec<_>>())?;
    let mut thresholds = Tensor::declare([nodes])?;
    thresholds.with_initializer(vec![number::<R>(0.5); count])?;
    Ok(UpdatePlan::simultaneous((network_transition(
        &graph,
        &thresholds,
        &mut active,
    )?,)))
}
fn categorical_program<R: Representation<Domain = Real> + Float>(
    count: usize,
) -> Result<UpdatePlan> {
    let categories = Axis::with_length(2)?;
    let mut population =
        CategoricalState::declare([Axis::with_length(count)?], categories.clone())?;
    population
        .labels_mut()
        .with_initializer((0..count).map(|i| (i % 2) as u8).collect::<Vec<_>>())?;
    if count <= 255 {
        population
            .counts_mut()
            .with_initializer(vec![(count / 2) as u8; 2])?;
    } else {
        population
            .counts_mut()
            .with_initializer(vec![(count / 2) as u16; 2])?;
    }
    let events = Axis::with_length(count.saturating_sub(1))?;
    let mut pairs = Tensor::declare([events.clone(), Axis::with_length(2)?])?.with_integer_bounds(
        IntegerBounds::inclusive(0..=count.saturating_sub(1) as u128)?,
    )?;
    pairs.with_initializer(endpoints(count))?;
    let mut probabilities =
        Matrix::declare(categories.clone(), categories)?.with_representation::<R>()?;
    probabilities.with_initializer(vec![number::<R>(1.0); 4])?;
    let mut draws = Tensor::declare([events])?;
    draws.with_initializer(vec![number::<R>(0.25); count.saturating_sub(1)])?;
    Ok(UpdatePlan::ordered((OrderedReplacement::declare().apply(
        &mut population,
        &pairs,
        &probabilities,
        &draws,
    )?,)))
}
fn ising_program(count: usize) -> Result<UpdatePlan> {
    let nodes = Axis::with_length(count)?;
    let edges = Axis::with_length(count.saturating_sub(1))?;
    let mut spins = Tensor::declare([nodes.clone()])?.with_representation::<i8>()?;
    spins.with_initializer(vec![1_i8; count])?;
    let mut fields = Tensor::declare([nodes])?.with_representation::<i16>()?;
    fields.with_initializer(vec![0_i16; count])?;
    let mut pairs = Tensor::declare([edges.clone(), Axis::with_length(2)?])?.with_integer_bounds(
        IntegerBounds::inclusive(0..=count.saturating_sub(1) as u128)?,
    )?;
    pairs.with_initializer(endpoints(count))?;
    let mut couplings = Tensor::declare([edges])?.with_representation::<i8>()?;
    couplings.with_initializer(vec![1_i8; count.saturating_sub(1)])?;
    let mut energy = scalar(0_i64)?;
    Ok(UpdatePlan::ordered((IsingEnergy::declare(
        &spins, &pairs, &couplings, &fields,
    )
    .write_result_to(&mut energy)?,)))
}
fn radial_program<R: Representation<Domain = Real> + Float>(power: bool) -> Result<UpdatePlan> {
    let mut result = scalar(number::<R>(0.0))?;
    let distance = scalar(number::<R>(2.0))?;
    let effect = if power {
        let mut law = PowerLaw::declare()?;
        law.strength_mut().with_initializer(number::<R>(1.0))?;
        law.exponent_mut().with_initializer(number::<R>(2.0))?;
        law.radial_force(&distance).write_result_to(&mut result)?
    } else {
        let mut law = Spring::declare()?;
        law.stiffness_mut().with_initializer(number::<R>(1.0))?;
        law.rest_length_mut().with_initializer(number::<R>(1.0))?;
        law.radial_force(&distance).write_result_to(&mut result)?
    };
    Ok(UpdatePlan::ordered((effect,)))
}
fn clock_program<R: Representation<Domain = Real> + Float>() -> Result<UpdatePlan> {
    let mut clock = Clock::declare()?;
    clock.time_mut().with_initializer(number::<R>(0.0))?;
    clock.transitions_mut().with_initializer(0_u64)?;
    Ok(UpdatePlan::ordered((advance_clock(
        &mut clock,
        &scalar(number::<R>(0.001))?,
    )?,)))
}
fn measure(
    context: &ExecutionContext,
    precision: &str,
    count: usize,
    name: &str,
    program: UpdatePlan,
) -> Result<()> {
    let start = Instant::now();
    let prepared = program.prepare(context)?;
    let prepare_ns = start.elapsed().as_nanos();
    let start = Instant::now();
    let mut run = prepared.instantiate()?;
    let instantiate_ns = start.elapsed().as_nanos();
    for _ in 0..3 {
        run.execute()?;
    }
    let repeats =
        if count > 1024 && matches!(name, "heal_springs" | "break_springs" | "ising_energy") {
            5
        } else {
            50
        };
    let start = Instant::now();
    for _ in 0..repeats {
        run.execute()?;
    }
    let step_ns = start.elapsed().as_nanos() as f64 / repeats as f64;
    black_box(run.completed_steps());
    println!("MEASUREMENT,{precision},{count},{name},{prepare_ns},{instantiate_ns},{step_ns}");
    Ok(())
}
fn suite<R: Representation<Domain = Real> + Float>(context: &ExecutionContext) -> Result<()> {
    let precision = std::any::type_name::<R>();
    for count in [32, 4096] {
        for name in [
            "clear_acceleration",
            "spring_acceleration",
            "linear_drag",
            "explicit_euler",
            "semi_implicit_euler",
            "reflect",
            "periodic",
            "clamp",
            "break_springs",
            "heal_springs",
            "langevin",
            "kinetic_energy",
            "kinetic_temperature",
            "particle_transition",
        ] {
            measure(
                context,
                precision,
                count,
                name,
                particle_program::<R>(count, name)?,
            )?;
        }
        measure(
            context,
            precision,
            count,
            "network_transition",
            graph_program::<R>(count)?,
        )?;
        measure(
            context,
            precision,
            count,
            "ordered_replacement",
            categorical_program::<R>(count)?,
        )?;
    }
    measure(
        context,
        precision,
        1,
        "spring_radial_force",
        radial_program::<R>(false)?,
    )?;
    measure(
        context,
        precision,
        1,
        "power_law_radial_force",
        radial_program::<R>(true)?,
    )?;
    measure(
        context,
        precision,
        1,
        "advance_clock",
        clock_program::<R>()?,
    )?;
    Ok(())
}
fn main() -> Result<()> {
    let mixed = std::env::args().any(|arg| arg == "mixed");
    let context = if mixed {
        ExecutionContext::builder()
            .mode(ExecutionMode::Mixed)
            .require_gpu()
            .gpu_memory_limit_bytes(256 * 1024 * 1024)
            .build()?
    } else {
        ExecutionContext::cpu()?
    };
    println!("BACKEND_BEFORE {:?}", context.report());
    suite::<f32>(&context)?;
    suite::<f64>(&context)?;
    for count in [32, 4096] {
        measure(
            &context,
            "integer",
            count,
            "ising_energy",
            ising_program(count)?,
        )?;
    }
    println!("BACKEND_AFTER {:?}", context.report());
    Ok(())
}
