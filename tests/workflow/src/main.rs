//! Independent application fixture: physics observes, Workflow schedules and records.
use scientific_workflow::{
    ComputeRequirement, CpuAllocation, InitializationContext, UnitResult,
    simulation::{Measurement, RunningSimulation, Simulation},
    state::{StateSchemaProvider, StateTime},
};
use serde::Deserialize;
use staged_physics::math::execution::ResourceLease;
use staged_physics::prelude::*;
use std::{path::Path, sync::Arc};

/// Retains the external admission for every descendant mathematical owner.
struct Admission {
    _cpu: CpuAllocation,
}
impl ResourceLease for Admission {}

/// This fixture deliberately has no model parameters or scientific randomness.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {}
struct Model;
struct Running {
    run: StateProgramInstance,
    velocities: Tensor,
    kinetic: PreparedObservation<ScalarObservation>,
    ising: PreparedObservation<ScalarObservation>,
}

#[scientific_workflow::simulation("physical-observations")]
impl Simulation for Model {
    type Parameters = Parameters;
    type Running = Running;
    const COMPUTE: ComputeRequirement = ComputeRequirement::BackendManagedNativeCpu;
    fn observation_schema() -> StateSchemaProvider {
        StateSchemaProvider::new(
            "physical-observations.v1",
            br#"{"fields":[{"name":"velocities"},{"name":"kinetic"},{"name":"ising"}]}"#,
        )
    }
    fn define(_: Parameters) -> UnitResult<Self> {
        Ok(Self)
    }
    fn start(self, initialization: &InitializationContext) -> UnitResult<Running> {
        let allocation = initialization
            .cpu_allocation()
            .ok_or("missing native CPU grant")?
            .clone();
        let context = ExecutionContext::cpu_with_resources(
            CpuResources::bounded(allocation.capacity())?,
            Some(Arc::new(Admission { _cpu: allocation })),
        )?;
        let mut particles = Particles::declare(Axis::with_length(2)?, Axis::with_length(1)?)?;
        particles
            .velocities_mut()
            .with_initializer(real!([[2], [4]]))?;
        particles
            .inverse_masses_mut()
            .with_initializer(real!([1, 0.5]))?;
        particles.alive_mut().with_initializer(constant(true))?;
        particles.rigid_mut().with_initializer(constant(false))?;
        let transition = (&mut *particles.velocities_mut())
            .scalar_addition(real!(1))
            .write_result_to(ThisObject)?;

        let sites = Axis::with_length(2)?;
        let edges = Axis::with_length(1)?;
        let mut spins = Tensor::declare([sites.clone()])?.with_representation::<i8>()?;
        spins.with_initializer(vec![1_i8, -1])?;
        let mut endpoints =
            Tensor::declare([edges.clone(), Axis::with_length(2)?])?.with_representation::<u8>()?;
        endpoints.with_initializer(vec![0_u8, 1])?;
        let mut couplings = Tensor::declare([edges])?.with_representation::<i16>()?;
        couplings.with_initializer(vec![4_i16])?;
        let mut fields = Tensor::declare([sites])?.with_representation::<i32>()?;
        fields.with_initializer(vec![2_i32, -3])?;

        let prepared = State::declare()
            .include(particles.velocities())
            .include(particles.inverse_masses())
            .include(particles.alive())
            .include(particles.rigid())
            .include(&spins)
            .include(&endpoints)
            .include(&couplings)
            .include(&fields)
            .with_transition(UpdatePlan::ordered((transition,)))
            .prepare(&context)?;
        let kinetic = prepared.prepare_observation(KineticObservable::declare(
            &particles,
            ParticleSelection::Alive,
            KineticQuantity::Energy,
        ))?;
        let ising = prepared.prepare_observation(IsingEnergy::declare(
            &spins, &endpoints, &couplings, &fields,
        ))?;
        Ok(Running {
            run: prepared.instantiate()?,
            velocities: particles.velocities().clone(),
            kinetic,
            ising,
        })
    }
}
impl RunningSimulation for Running {
    fn time(&self) -> StateTime {
        StateTime::from_iteration(self.run.completed_steps())
    }
    fn advance(&mut self) -> UnitResult {
        Ok(self.run.execute()?)
    }
    fn observe(&self, observable: &str) -> UnitResult<Measurement> {
        match observable {
            "velocities" => Ok(Measurement::new(
                self.run
                    .observe(&self.velocities)?
                    .into_native_values::<f32>()?,
            )),
            "kinetic" => Ok(Measurement::new(
                self.run.observe(&self.kinetic)?.native_value::<f32>()?,
            )),
            "ising" => Ok(Measurement::new(
                self.run.observe(&self.ising)?.native_value::<i128>()?,
            )),
            _ => Err(format!("unknown physical observable `{observable}`").into()),
        }
    }
}
fn main() {
    if let Err(error) = scientific_workflow::run(Path::new(".")) {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
