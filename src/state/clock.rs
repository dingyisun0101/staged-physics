//! Physical time and stochastic/update coordinates are checkpointed math objects.
use staged_math::{
    Result,
    domain::{Integer, Real},
    scalar::{IntegerBounds, Scalar},
};
/// Explicit physical time and completed physical transitions; independent of scheduling.
pub struct Clock {
    time: Scalar,
    transitions: Scalar,
}
impl Clock {
    /// Declares an uninitialized physical clock. Attach sources immediately or in a batch.
    /// Transitions have an unsigned lifetime bound through u64::MAX for indexed randomness.
    pub fn declare() -> Result<Self> {
        Ok(Self {
            time: Scalar::declare()?.with_domain::<Real>()?,
            transitions: Scalar::declare()?
                .with_domain::<Integer>()?
                .with_integer_bounds(IntegerBounds::inclusive(0_u64..=u64::MAX)?)?,
        })
    }
    /// Physical time, in the model's documented time unit.
    pub fn time(&self) -> &Scalar {
        &self.time
    }
    /// Initialization or first-binding access to physical time.
    pub fn time_mut(&mut self) -> &mut Scalar {
        &mut self.time
    }
    /// Completed physical transition coordinate, distinct from workflow task indices.
    pub fn transitions(&self) -> &Scalar {
        &self.transitions
    }
    /// Initialization or first-binding access to the transition coordinate.
    pub fn transitions_mut(&mut self) -> &mut Scalar {
        &mut self.transitions
    }
}
