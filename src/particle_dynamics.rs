//! Stage a prescribed step with an explicit clock. A custom step can prepare
//! a read-only view of persistent connections once before the four stages.

use crate::{
    Convention, Error, ForceSum, ParticleError, ParticleFields, ParticleMotion, ParticleRk4,
    Particles, Result, RungeKutta4, SimulationTime, TimeStep,
    compute::{Element, Field, ReadSet, Transition, Workspace},
    math::PairWorkspace,
    particle_fields::kernel_error,
    particle_rk4::stage_times,
};
use std::marker::PhantomData;

/// Equations and authorized targets before the step size is supplied.
#[must_use = "choose an integration method to create a transition"]
pub struct ParticleDynamics<M: Convention, F>(F, PhantomData<M>);

impl<M: Convention, F: FnOnce(TimeStep) -> Result<Transition>> ParticleDynamics<M, F> {
    pub(super) fn new(build: F) -> Self {
        Self(build, PhantomData)
    }

    /// Advance positions, velocities and physical time simultaneously.
    /// Each logical step reads the time at its starting boundary.
    pub fn integrate(self, _: RungeKutta4, step: M::Step) -> Result<Transition> {
        let dt = M::step(step);
        stage_times(0.0, dt).map_err(kernel_error)?;
        (self.0)(TimeStep(dt))
    }
}

/// A single trial over the current particle state. Prepare any index of
/// persistent rows once, then consume the trial with [Self::forces].
pub struct ParticleStep<'a, const D: usize> {
    state: Particles<'a, D>,
    time: f64,
    step: TimeStep,
    rk: &'a mut ParticleRk4<D>,
    partitions: &'a crate::compute::Partitions,
}

/// A weighted endpoint produced by the authorized step. The transition
/// publishes it only after every operation in the step has succeeded.
pub struct ParticleProposal<'a, const D: usize>(ParticleMotion<'a, D>);

impl<'a, const D: usize> ParticleStep<'a, D> {
    /// Starting state for preparing read-only interactions.
    pub fn particles(&self) -> Particles<'_, D> {
        self.state
    }

    /// Run the prescribed method, supplying the same law at every stage.
    pub fn forces(
        self,
        law: impl FnMut(&mut ForceSum<'_, D>) -> std::result::Result<(), ParticleError>,
    ) -> Result<ParticleProposal<'a, D>> {
        self.rk
            .advance(self.state, self.time, self.step, law)
            .map(ParticleProposal)
            .map_err(kernel_error)
    }
}

impl<M: Convention, const D: usize> ParticleFields<'_, M, D> {
    /// Declare one typed radial interaction. A compatible resident provider
    /// can prepare the same law over these exact fields and step size.
    pub fn radial_dynamics<'a, N: crate::math::law::Term<f64, Value = f64>>(
        &'a mut self,
        time: &'a mut SimulationTime<M>,
        interaction: crate::RadialInteraction<D, N>,
    ) -> ParticleDynamics<M, impl FnOnce(TimeStep) -> Result<Transition> + 'a> {
        ParticleDynamics(
            move |dt: TimeStep| {
                #[cfg(feature = "cuda")]
                let stage = crate::cuda_particles::Stage::new(self, time, interaction, dt);
                let n = self.count();
                let step = if interaction.index_on_host(n) {
                    let bytes = PairWorkspace::storage_bytes(n).map_err(|_| Error::SizeOverflow)?;
                    let index = Workspace::new(bytes, move || {
                        PairWorkspace::new(n).map_err(|_| Error::AllocationFailed)
                    });
                    let motion = self.dynamics_with(time, (), index, move |step, (), index| {
                        let partitions = step.partitions;
                        step.forces(|sum| interaction.apply_host(sum, Some(index), partitions))
                    });
                    (motion.0)(dt)?
                } else {
                    let motion = self.dynamics_with(
                        time,
                        (),
                        Workspace::new(0, || Ok(())),
                        move |step, (), ()| {
                            let partitions = step.partitions;
                            step.forces(|sum| interaction.apply_host(sum, None, partitions))
                        },
                    );
                    (motion.0)(dt)?
                };
                #[cfg(feature = "parallel")]
                let step = step.with_cpu_workload(
                    crate::RADIAL_RK4_WORKLOAD,
                    n.checked_mul(n).ok_or(Error::SizeOverflow)?,
                )?;
                #[cfg(feature = "cuda")]
                let step = step.with_device_stage(stage)?;
                Ok(step)
            },
            PhantomData,
        )
    }

    /// Declare a force law that needs no additional fields or private buffers.
    pub fn dynamics<'a>(
        &'a mut self,
        time: &'a mut SimulationTime<M>,
        law: impl Fn(&mut ForceSum<'_, D>) -> std::result::Result<(), ParticleError>
        + Send
        + Sync
        + 'static,
    ) -> ParticleDynamics<M, impl FnOnce(TimeStep) -> Result<Transition> + 'a> {
        self.dynamics_with(
            time,
            (),
            Workspace::new(0, || Ok(())),
            move |step, (), ()| step.forces(&law),
        )
    }

    /// Read additional live fields at the start of a step. The callback
    /// receives independent scratch for the law. Rebuild it from those reads
    /// before calling [ParticleStep::forces]. Never store physical state there.
    pub fn dynamics_with<'a, R: ReadSet + 'a, W: Send + 'static>(
        &'a mut self,
        time: &'a mut SimulationTime<M>,
        reads: R,
        work: Workspace<W>,
        build: impl for<'s, 'r> Fn(
            ParticleStep<'s, D>,
            R::Slices<'r>,
            &mut W,
        ) -> Result<ParticleProposal<'s, D>>
        + Send
        + Sync
        + 'static,
    ) -> ParticleDynamics<M, impl FnOnce(TimeStep) -> Result<Transition> + 'a> {
        ParticleDynamics(
            move |dt: TimeStep| {
                let n = self.count();
                let bytes = ParticleRk4::<D>::storage_bytes(n).map_err(|_| Error::SizeOverflow)?;
                let scratch = Workspace::new(bytes, move || {
                    ParticleRk4::<D>::new(n).map_err(kernel_error)
                })
                .zip(work)?;
                let masses = self.m.field();
                self.v.field().manifest().simultaneous(
                    (&mut self.x.0, &mut self.v.0, &mut time.0),
                    |(x, v, mut t)| {
                        let mut x = x.into_compute();
                        let mut v = v.into_compute();
                        t.update("advance particle time", move |old, out| {
                            let (_, end) = stage_times(old[0], dt.0).map_err(kernel_error)?;
                            out[0] = end;
                            Ok(())
                        })?;
                        x.overwrite_pair_with_workspace(
                            &mut v,
                            "particle RK4",
                            ((masses, t.read()), reads),
                            scratch,
                            move |(x, v), ((m, t), extra), (qx, qv), partitions, (rk, work)| {
                                let state = Particles::bound(x, v, m).map_err(kernel_error)?;
                                let ParticleProposal(next) = build(
                                    ParticleStep {
                                        state,
                                        time: t[0],
                                        step: dt,
                                        rk,
                                        partitions,
                                    },
                                    extra,
                                    work,
                                )?;
                                qx.copy_from_slice(next.positions.as_flattened());
                                qv.copy_from_slice(next.velocities.as_flattened());
                                Ok(())
                            },
                        )
                    },
                )
            },
            PhantomData,
        )
    }

    /// Declare a post-motion change of velocities and model-owned connection
    /// state. The model sees the weighted endpoint and any additional reads.
    /// It must write both output tables completely on success. Failure discards
    /// this proposal and all earlier changes in the same logical step.
    pub fn boundary_with<L: Element, R: ReadSet, W: Send + 'static>(
        &mut self,
        links: &mut Field<L>,
        reads: R,
        work: Workspace<W>,
        law: impl for<'r> Fn(
            Particles<'_, D>,
            &[L],
            R::Slices<'r>,
            (&mut [[f64; D]], &mut [L]),
            &mut W,
        ) -> Result<()>
        + Send
        + Sync
        + 'static,
    ) -> Result<Transition> {
        let state = (self.x.field(), self.m.field());
        self.v
            .field()
            .manifest()
            .simultaneous((&mut self.v.0, links), |(v, mut links)| {
                v.into_compute().overwrite_pair_with_workspace(
                    &mut links,
                    "particle boundary",
                    (state, reads),
                    work,
                    move |(v, rows), ((x, m), extra), (next, output), _, work| {
                        let particles = Particles::bound(x, v, m).map_err(kernel_error)?;
                        law(
                            particles,
                            rows,
                            extra,
                            (next.as_chunks_mut::<D>().0, output),
                            work,
                        )?;
                        if !next.iter().all(|v| v.is_finite()) {
                            return Err(Error::Kernel("non-finite boundary velocity"));
                        }
                        Ok(())
                    },
                )
            })
    }
}
