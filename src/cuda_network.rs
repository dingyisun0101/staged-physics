//! A mixed block keeps both RK4 vectors and the physical clock on device.
//! The CPU owns lifetime IDs. Adjacency is derived, never checkpointed.
use crate::{
    Connection, Convention, Error, ParticleFields, Result, SimulationTime, SpringNetwork, TimeStep,
    compute::{DeviceBindings, DeviceBlock, Field, HostExchange, Transition},
    cuda,
    cuda_particles::{Code, Motion},
    math::law::Term,
    network::{Active, Events, buffer},
    selection::{reserved, table, total},
};
use std::sync::Arc;

/// Compact partner lists in ascending lifetime order. The first n+1
/// entries are absolute offsets, followed by at most two entries per slot.
struct Adjacency<const D: usize> {
    active: Active,
    // Keep slot order for the event solver. The device lists use ID order.
    rows: Vec<Connection<D>>,
    cursor: Vec<i32>,
    packed: Vec<i32>,
}

impl<const D: usize> Adjacency<D> {
    fn build<N>(&mut self, net: &SpringNetwork<D, N>, ids: &[u64]) -> Result<()> {
        self.rows.clear();
        net.fill_rows(ids, |row| {
            self.rows.push(row);
            Ok(())
        })?;
        let active = self.active.ordered(net, &self.rows)?;
        let n = self.cursor.len();
        let offsets = &mut self.packed[..=n];
        offsets.fill(0);
        for row in active.iter() {
            for i in row.pair().endpoints() {
                offsets[i + 1] += 1;
            }
        }
        // The offer checks n+1+2k against the signed index range.
        offsets[0] = i32::try_from(n + 1).map_err(|_| Error::SizeOverflow)?;
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        self.cursor.copy_from_slice(&offsets[..n]);
        for row in active.iter() {
            let [a, b] = row.pair().endpoints();
            for (i, j) in [(a, b), (b, a)] {
                let index = usize::try_from(self.cursor[i]).map_err(|_| Error::SizeOverflow)?;
                self.packed[index] = i32::try_from(j).map_err(|_| Error::SizeOverflow)?;
                self.cursor[i] += 1;
            }
        }
        Ok(())
    }
}

struct Connected<const D: usize, N> {
    net: Arc<SpringNetwork<D, N>>,
    motion: Motion,
    points: Vec<[f64; D]>,
    events: Events<D>,
    adjacency: Adjacency<D>,
    current: Vec<u64>,
    next: Vec<u64>,
}

impl<const D: usize, N: 'static> DeviceBlock for Connected<D, N> {
    fn advance(&mut self, steps: u64) -> Result<()> {
        for _ in 0..steps {
            self.motion.endpoint(self.points.as_flattened_mut())?;
            let momentum = self.events.resolve(
                &self.net,
                &self.points,
                &self.current,
                &self.adjacency.rows,
                &mut self.next,
            )?;
            // Every impulse comes from a membership change. With no
            // events the endpoint check already finished this step.
            if self.next != self.current {
                self.adjacency.build(&self.net, &self.next)?;
                self.motion
                    .publish(&self.adjacency.packed, momentum.as_flattened())?;
                std::mem::swap(&mut self.current, &mut self.next);
            }
        }
        Ok(())
    }
}

/// Offer one complete schedule. Pure device requests are ineligible even
/// when motion, impulses and the kinetic observation all run on CUDA.
pub(super) fn offer<M: Convention, const D: usize, N: Term<f64, Value = f64>>(
    step: Transition,
    particles: &ParticleFields<'_, M, D>,
    time: &SimulationTime<M>,
    ids: &Field<u64>,
    net: Arc<SpringNetwork<D, N>>,
    dt: TimeStep,
) -> Result<Transition> {
    let (n, k) = (net.count(), net.state_len() - 1);
    let cells = n.checked_mul(D).ok_or(Error::SizeOverflow)?;
    let Some(packed) = k.checked_mul(2).and_then(|m| m.checked_add(n + 1)) else {
        return Ok(step);
    };
    let Some(items) = n.checked_mul(n) else {
        return Ok(step);
    };
    if n == 0 || D > 32 || cells > cuda::MAX_LENGTH / 5 || i32::try_from(packed).is_err() {
        return Ok(step);
    }
    let vector = table::<f64>(cells).map_err(|_| Error::SizeOverflow)?;
    let rows = table::<i32>(packed).map_err(|_| Error::SizeOverflow)?;
    let bytes = total(&[
        // Seven motion tables plus mass, clock, device status and adjacency.
        table::<f64>(7 * cells + n + 1).map_err(|_| Error::SizeOverflow)?,
        size_of::<u32>(),
        rows,
        // Position download, proposed and current IDs, adjacency construction and exact solve.
        vector,
        table::<u64>(2 * (k + 1)).map_err(|_| Error::SizeOverflow)?,
        rows,
        table::<i32>(n).map_err(|_| Error::SizeOverflow)?,
        table::<Connection<D>>(k).map_err(|_| Error::SizeOverflow)?,
        Active::bytes(n, k)?,
        Events::<D>::bytes(&net)?,
    ])
    .map_err(|_| Error::SizeOverflow)?;
    let exchange = HostExchange {
        download_bytes: vector + 2 * size_of::<u32>(),
        upload_bytes: vector + rows,
        synchronizations: 2,
    };
    let mut fields =
        DeviceBindings::<Connected<D, N>>::new("cuda-rk4-host-connections", items, bytes)
            .with_host_exchange(exchange);
    let x = fields.state(particles.x.field(), [n, D], |b| b.motion.positions())?;
    let v = fields.state(particles.v.field(), [n, D], |b| b.motion.velocities())?;
    let m = fields.input(particles.m.field(), [n])?;
    let t = fields.state(time.field(), [], |b| b.motion.clock())?;
    let links = fields.state(ids, [k + 1], |b| Ok(b.current.clone()))?;
    fields.reduction(
        &particles.m.kinetic,
        (particles.v.field(), particles.m.field()),
        |b| b.motion.energy(),
    )?;
    let (radial, spring) = (net.radial, net.spring);
    step.with_device_block(
        fields,
        move || Code::compile(radial, Some(spring)),
        move |code, data| {
            let mut adjacency = Adjacency {
                active: Active::new(n, k)?,
                rows: reserved(k).map_err(|_| Error::AllocationFailed)?,
                cursor: buffer(n, 0)?,
                packed: buffer(packed, 0)?,
            };
            let mut current = buffer(k + 1, 0)?;
            current.copy_from_slice(data.get(&links)?);
            adjacency.build(&net, &current)?;
            let motion = code.bind(
                [data.get(&x)?, data.get(&v)?, data.get(&m)?, data.get(&t)?],
                dt.0,
                radial.radius,
                Some(&adjacency.packed),
            )?;
            Ok(Connected {
                net: net.clone(),
                motion,
                points: buffer(n, [0.; D])?,
                events: Events::new(&net)?,
                adjacency,
                current,
                next: buffer(k + 1, 0)?,
            })
        },
    )
}
