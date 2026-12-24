//! Direct use of the standalone numerical API, with reusable native buffers.
use super::{
    BATCH, CartesianSpace, DT, Engine, Impulse, Input, K, LINK, LinearSpring, Output, PERIOD,
    RADIUS, Result, boundary::Boundary,
};
use staged_physics::{
    ConnectionOrder, Mass, ParticleRk4, Particles, TimeStep,
    math::{PairMode, PairWorkspace, sum_tree},
};

pub(super) struct Host {
    x: Vec<[f64; 2]>,
    v: Vec<[f64; 2]>,
    m: Vec<Mass>,
    space: CartesianSpace<2>,
    spring: LinearSpring,
    rk: ParticleRk4<2>,
    search: Option<PairWorkspace>,
    workers: Option<super::workers::Workers>,
    t: f64,
    completed: u64,
    links: Boundary,
    order: ConnectionOrder,
    live: LinearSpring,
}

impl Host {
    pub(super) fn new(input: Input, mode: &str, diagnostic: bool) -> Result<Self> {
        let n = input.x.len();
        Ok(Self {
            x: input.x,
            v: input.v,
            m: input.masses.into_iter().map(Mass).collect(),
            space: CartesianSpace::periodic([PERIOD; 2])?,
            spring: LinearSpring::new(K)?,
            rk: ParticleRk4::new(n)?,
            workers: super::workers::Workers::for_mode(n, mode)?,
            search: (mode == "indexed")
                .then(|| PairWorkspace::new(n))
                .transpose()?,
            t: 0.,
            completed: 0,
            links: Boundary::new(n, diagnostic)?,
            order: ConnectionOrder::bounded(3 * n / 4)?,
            live: LinearSpring::new(LINK)?,
        })
    }
    fn advance(&mut self) -> Result<()> {
        for _ in 0..BATCH {
            let state = Particles::new(&self.x, &self.v, &self.m)?;
            let ordered = self.order.by_id(&self.links.active)?;
            let next = self.rk.advance(state, self.t, TimeStep(DT), |sum| {
                if let Some(workers) = &mut self.workers {
                    workers.apply(sum, &self.space, RADIUS, self.spring)
                } else if let Some(search) = &mut self.search {
                    sum.indexed_neighbors(&self.space, RADIUS, PairMode::Unordered, search, |hit| {
                        Ok(self.spring.pair_force(hit.displacement))
                    })
                } else {
                    sum.neighbors(&self.space, RADIUS, PairMode::Unordered, |hit| {
                        Ok(self.spring.pair_force(hit.displacement))
                    })
                }?;
                sum.connections(&self.space, ordered, |_, d| Ok(self.live.pair_force(d)))
            })?;
            self.x.copy_from_slice(next.positions);
            self.v.copy_from_slice(next.velocities);
            if let Some(update) = self.links.resolve(&self.x)? {
                for ((v, j), &mass) in self.v.iter_mut().zip(update.momentum).zip(&self.m) {
                    for (u, &a) in v.iter_mut().zip(j) {
                        *u = Impulse(a).apply(mass, *u)?;
                    }
                }
            }
            self.t += DT;
            self.completed += 1;
        }
        Ok(())
    }
}

impl Engine for Host {
    fn dispatch(&mut self) -> super::cost::Dispatch {
        super::cost::Dispatch::native(self.workers.as_ref())
    }
    fn provider(&self) -> &'static str {
        if self.workers.is_some() {
            "native-workers"
        } else if self.search.is_some() {
            "native-indexed"
        } else {
            "native-direct"
        }
    }
    fn batch(&mut self) -> Result<()> {
        if let Some(workers) = &self.workers {
            let pool = workers.pool.clone();
            pool.install(|| self.advance().map_err(|e| e.to_string()))?;
            Ok(())
        } else {
            self.advance()
        }
    }
    fn counts(&self) -> [usize; 6] {
        self.links.counts
    }
    fn observe(&mut self) -> Result<(f64, Vec<u64>)> {
        let value = sum_tree(self.m.len(), |i| {
            let [a, b] = self.v[i];
            0.5 * self.m[i].0 * (a * a + b * b)
        });
        if !value.is_finite() {
            return Err("nonfinite kinetic energy".into());
        }
        Ok((value, self.links.ids.clone()))
    }
    fn finish(self: Box<Self>) -> Result<Output> {
        Ok(Output {
            x: self.x.into_flattened(),
            v: self.v.into_flattened(),
            time: self.t,
            completed: self.completed,
        })
    }
}
