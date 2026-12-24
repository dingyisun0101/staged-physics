//! Independent Rayon driver. Allocate the pool and row totals once per run.
use super::Result;
use rayon::prelude::*;
use staged_physics::{Force, ForceSum, LinearSpring, ParticleError, math::CartesianSpace};
use std::sync::Arc;

pub(super) const COUNT: usize = 4;

pub(super) struct Workers {
    pub pool: Arc<rayon::ThreadPool>,
    rows: Vec<[Force; 2]>,
    // Prepared independently of the staged partition implementation.
    chunk: usize,
}

impl Workers {
    pub fn for_mode(n: usize, mode: &str) -> Result<Option<Self>> {
        let count = match mode {
            "workers2" => 2,
            "workers3" => 3,
            "workers" | "workers4" => COUNT,
            _ => return Ok(None),
        };
        let pool = rayon::ThreadPoolBuilder::new().num_threads(count).build()?;
        if pool.current_num_threads() != count {
            return Err("incorrect worker count".into());
        }
        // Target one or two chunks per worker on small fields, using the
        // same size limits as the staged kernel. The final chunk can be short.
        let chunk = match n {
            0..16 => 8,
            _ if n <= count * 8 => n.div_ceil(count).max(4),
            _ if n <= count * 16 => n.div_ceil(count * 2),
            _ => 8,
        };
        Ok(Some(Self {
            chunk,
            pool: Arc::new(pool),
            rows: vec![[Force(0.); 2]; n],
        }))
    }

    pub fn apply(
        &mut self,
        sum: &mut ForceSum<'_, 2>,
        space: &CartesianSpace<2>,
        radius: f64,
        spring: LinearSpring,
    ) -> std::result::Result<(), ParticleError> {
        let state = sum.particles();
        let view = space.neighbors(state.positions(), radius)?;
        self.rows
            .par_chunks_mut(self.chunk)
            .enumerate()
            .try_for_each(|(k, rows)| {
                for (offset, row) in rows.iter_mut().enumerate() {
                    let i = k * self.chunk + offset;
                    let mut total = [Force(0.); 2];
                    for hit in view.incident(i).ok_or(ParticleError::Shape)? {
                        let pair = spring.pair_force(hit.displacement);
                        let part = if hit.pair.endpoints()[0] == i {
                            pair.first
                        } else {
                            pair.second
                        };
                        for (f, x) in total.iter_mut().zip(part) {
                            f.0 += x.0;
                            if !f.0.is_finite() {
                                return Err(ParticleError::Force(i));
                            }
                        }
                    }
                    *row = total;
                }
                Ok(())
            })?;
        for (i, row) in self.rows.iter().enumerate() {
            sum.add(i, *row)?;
        }
        Ok(())
    }
}
