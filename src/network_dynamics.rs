//! Order the endpoint solve after the four stages, with a single publication.
use crate::{
    Connection, Convention, Error, Impulse, ParticleDynamics, ParticleFields, ParticleRk4,
    Particles, Result, SimulationTime, SpringNetwork, TimeStep,
    compute::{Field, FixedTable, Transition, Workspace},
    math::{PairWorkspace, law::Term},
    network::{Active, Events},
    particle_fields::kernel_error,
    particle_rk4::stage_times,
};
use std::sync::Arc;

impl<M: Convention, const D: usize> ParticleFields<'_, M, D> {
    /// Integrate radial forces and all live springs, then select connections
    /// and apply impulses. The field layout is defined by [SpringNetwork].
    /// A supported provider keeps motion on CUDA and resolves events on CPU.
    pub fn connected_dynamics<'a, N: Term<f64, Value = f64>>(
        &'a mut self,
        time: &'a mut SimulationTime<M>,
        ids: &'a mut Field<u64>,
        network: SpringNetwork<D, N>,
    ) -> ParticleDynamics<M, impl FnOnce(TimeStep) -> Result<Transition> + 'a> {
        ParticleDynamics::new(move |dt| {
            let n = self.count();
            if network.count() != n || ids.shape() != [network.state_len()] {
                return Err(Error::ShapeMismatch);
            }
            let k = network.state_len() - 1;
            let net = Arc::new(network);
            let indexed = net.radial.index_on_host(n);
            let index_bytes = if indexed {
                PairWorkspace::storage_bytes(n).map_err(|_| Error::SizeOverflow)?
            } else {
                0
            };
            let bytes = ParticleRk4::<D>::storage_bytes(n)
                .map_err(|_| Error::SizeOverflow)?
                .checked_add(Active::bytes(n, k)?)
                .and_then(|b| b.checked_add(index_bytes))
                .ok_or(Error::SizeOverflow)?;
            let motion = Workspace::new(bytes, move || {
                Ok((
                    ParticleRk4::<D>::new(n).map_err(kernel_error)?,
                    Active::new(n, k)?,
                    indexed
                        .then(|| PairWorkspace::new(n))
                        .transpose()
                        .map_err(|_| Error::AllocationFailed)?,
                ))
            });
            let init = net.clone();
            let events = Workspace::new(Events::<D>::bytes(&net)?, move || Events::<D>::new(&init));
            // Each instruction rebuilds its live rows from the published IDs.
            // A tight host grant can therefore reuse one preallocated table.
            let motion = motion.zip(FixedTable::<Connection<D>>::workspace(k)?)?;
            let events = events.zip(FixedTable::<Connection<D>>::workspace(k)?)?;
            let forces = net.clone();
            let changes = net.clone();
            let masses = self.m.field();
            let step = masses.manifest().ordered(
                (&mut self.x.0, &mut self.v.0, &mut *ids, &mut time.0),
                |(x, v, mut links, mut t)| {
                    let mut x = x.into_compute();
                    let mut v = v.into_compute();
                    x.overwrite_pair_with_workspace(
                        &mut v,
                        "connected RK4",
                        (masses, t.read(), links.read()),
                        motion,
                        move |(x, v),
                              (m, t, ids),
                              (qx, qv),
                              partitions,
                              ((rk, active, index), rows)| {
                            let state = Particles::bound(x, v, m).map_err(kernel_error)?;
                            forces.fill_rows(ids, |row| rows.push(row))?;
                            let ordered = active.ordered(&forces, rows)?;
                            let next = rk
                                .advance(state, t[0], dt, |sum| {
                                    forces.radial.apply_host(sum, index.as_mut(), partitions)?;
                                    sum.connections(&forces.radial.space, ordered, |_, d| {
                                        Ok(forces.spring.pair_force(d))
                                    })
                                })
                                .map_err(kernel_error)?;
                            qx.copy_from_slice(next.positions.as_flattened());
                            qv.copy_from_slice(next.velocities.as_flattened());
                            Ok(())
                        },
                    )?;
                    t.update("advance particle time", move |old, out| {
                        out[0] = stage_times(old[0], dt.0).map_err(kernel_error)?.1;
                        Ok(())
                    })?;
                    v.overwrite_pair_with_workspace(
                        &mut links,
                        "select spring connections",
                        (x.read(), masses),
                        events,
                        move |(v, old), (x, m), (after, next), _, (work, rows)| {
                            let state = Particles::<D>::bound(x, v, m).map_err(kernel_error)?;
                            changes.fill_rows(old, |row| rows.push(row))?;
                            let momentum =
                                work.resolve(&changes, state.positions(), old, rows, next)?;
                            for (i, ((out, &velocity), &impulse)) in after
                                .iter_mut()
                                .zip(v)
                                .zip(momentum.as_flattened())
                                .enumerate()
                            {
                                *out = Impulse(impulse)
                                    .apply(state.masses().at(i / D), velocity)
                                    .map_err(|_| Error::Kernel("invalid velocity jump"))?;
                            }
                            Ok(())
                        },
                    )
                },
            )?;
            #[cfg(feature = "parallel")]
            let step = step.with_cpu_workload(
                crate::NETWORK_RK4_WORKLOAD,
                n.checked_mul(n).ok_or(Error::SizeOverflow)?,
            )?;
            #[cfg(feature = "cuda")]
            let step = crate::cuda_network::offer(step, self, time, ids, net, dt)?;
            Ok(step)
        })
    }
}
