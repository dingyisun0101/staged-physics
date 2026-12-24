//! Direct use of the standalone numerical API, with reusable native buffers.
use super::{
    BATCH, CartesianSpace, DT, Engine, Input, K, LinearSpring, Output, PERIOD, RADIUS, Result,
};
use staged_physics::{
    Mass, ParticleRk4, Particles, TimeStep,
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
    t: f64,
    completed: u64,
}

impl Host {
    pub(super) fn new(input: Input, indexed: bool) -> Result<Self> {
        let n = input.x.len();
        Ok(Self {
            x: input.x,
            v: input.v,
            m: input.masses.into_iter().map(Mass).collect(),
            space: CartesianSpace::periodic([PERIOD; 2])?,
            spring: LinearSpring::new(K)?,
            rk: ParticleRk4::new(n)?,
            search: indexed.then(|| PairWorkspace::new(n)).transpose()?,
            t: 0.,
            completed: 0,
        })
    }
}

impl Engine for Host {
    fn provider(&self) -> &'static str {
        if self.search.is_some() {
            "native-indexed"
        } else {
            "native-direct"
        }
    }
    fn batch(&mut self) -> Result<()> {
        for _ in 0..BATCH {
            let state = Particles::new(&self.x, &self.v, &self.m)?;
            let next = self.rk.advance(state, self.t, TimeStep(DT), |sum| {
                if let Some(search) = &mut self.search {
                    sum.indexed_neighbors(&self.space, RADIUS, PairMode::Unordered, search, |hit| {
                        Ok(self.spring.pair_force(hit.displacement))
                    })
                } else {
                    sum.neighbors(&self.space, RADIUS, PairMode::Unordered, |hit| {
                        Ok(self.spring.pair_force(hit.displacement))
                    })
                }
            })?;
            self.x.copy_from_slice(next.positions);
            self.v.copy_from_slice(next.velocities);
            self.t += DT;
            self.completed += 1;
        }
        Ok(())
    }
    fn energy(&mut self) -> Result<f64> {
        let value = sum_tree(self.m.len(), |i| {
            let [a, b] = self.v[i];
            0.5 * self.m[i].0 * (a * a + b * b)
        });
        if !value.is_finite() {
            return Err("nonfinite kinetic energy".into());
        }
        Ok(value)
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
