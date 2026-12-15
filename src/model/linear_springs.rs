//! Fixed linear spring evolution using device-capable mathematical operations.

use crate::{Error, ErrorKind, Result, native::domain_error};
use num_traits::Float;
use staged_math::{
    MathematicalOperations, NewObject, ThisObject,
    domain::{Axis, Real},
    execution::UpdatePlan,
    initialization::InitializerRecipe,
    scalar::{Representation, Scalar},
    tensor::Matrix,
};

/// A dense, fixed network of unit-mass, zero-rest-length linear springs.
///
/// Each position/velocity column is an independent real component governed by the
/// same spring network. The acceleration of node `i` is the weighted sum of
/// `position[j] - position[i]` over its neighbors. Semi-implicit Euler advances
/// velocity first and uses that value to advance position. The Laplacian form
/// permits the mathematical matrix-product provider's normal rounding order.
pub struct LinearSpringNetwork {
    acceleration: Matrix,
    positions: Matrix,
    velocities: Matrix,
    step: Scalar,
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use super::*;
    use staged_math::execution::ExecutionContext;

    #[test]
    fn advances_and_restores_the_same_named_state() -> Result<()> {
        let mut springs = LinearSpringNetwork::declare(
            Axis::with_labels(["left", "right"])?.with_name("particle")?,
            Axis::with_labels(["x", "y"])?.with_name("component")?,
            vec![0.0_f64, 1.0, 1.0, 0.0],
            0.5,
        )?;
        springs.with_positions(vec![0.0_f64, 1.0, 2.0, -1.0])?;
        springs.with_velocities(vec![0.0_f64; 4])?;
        let context = ExecutionContext::cpu()?;
        let prepared = springs.evolution()?.prepare(&context)?;
        let mut state = prepared.instantiate()?;
        state.execute()?;
        assert_eq!(
            state.observe(springs.positions())?.native_values::<f64>()?,
            &[0.5, 0.5, 1.5, -0.5]
        );
        assert_eq!(
            state
                .observe(springs.velocities())?
                .native_values::<f64>()?,
            &[1.0, -1.0, -1.0, 1.0]
        );

        let checkpoint = state.checkpoint("linear springs v1")?;
        assert_eq!(checkpoint.owner_objects().len(), 4);
        let mut restored =
            prepared.instantiate_from_checkpoint(&checkpoint, "linear springs v1")?;
        assert_eq!(restored.completed_steps(), 1);
        restored.execute()?;
        assert_eq!(
            restored
                .observe(springs.positions())?
                .native_values::<f64>()?,
            &[1.25, -0.25, 0.75, 0.25]
        );
        assert_eq!(
            restored
                .observe(springs.velocities())?
                .native_values::<f64>()?,
            &[1.5, -1.5, -1.5, 1.5]
        );
        Ok(())
    }

    #[test]
    fn rejects_invalid_weights_and_time_step() -> Result<()> {
        let particles = Axis::with_length(2)?;
        let components = Axis::with_length(1)?;
        for (weights, dt) in [
            (vec![1.0_f32, 0.0, 0.0, 0.0], 0.5),
            (vec![0.0, 1.0, 2.0, 0.0], 0.5),
            (vec![0.0, -1.0, -1.0, 0.0], 0.5),
            (vec![0.0, f32::NAN, f32::NAN, 0.0], 0.5),
            (vec![0.0; 3], 0.5),
            (vec![0.0; 4], 0.0),
        ] {
            assert!(
                LinearSpringNetwork::declare(particles.clone(), components.clone(), weights, dt)
                    .is_err()
            );
        }
        Ok(())
    }
}

impl LinearSpringNetwork {
    /// Declares an evolution with row-major spring weights between particle labels.
    ///
    /// Weights must be symmetric, finite, and nonnegative, with a zero diagonal.
    /// A zero weight omits that spring. The time step must be finite and positive.
    /// The coefficient matrix stays dense, suitable for dense spring systems.
    pub fn declare<R: Representation + Float>(
        particles: Axis,
        components: Axis,
        mut weights: Vec<R>,
        time_step: R,
    ) -> Result<Self> {
        if !time_step.is_finite() || time_step <= R::zero() {
            return Err(domain_error(
                "linear spring time step must be finite and positive",
            ));
        }
        let count = particles.len();
        if particles.is_empty()
            || components.is_empty()
            || count.checked_mul(count) != Some(weights.len())
        {
            return Err(Error::new(
                ErrorKind::Indices,
                "linear springs require a nonempty square weight matrix and a component axis",
            ));
        }
        for particle in 0..count {
            let row = particle * count;
            if weights[row + particle] != R::zero() {
                return Err(domain_error(
                    "linear spring weights require a zero diagonal",
                ));
            }
            let mut total = R::zero();
            for neighbor in 0..count {
                let weight = weights[row + neighbor];
                if !weight.is_finite()
                    || weight < R::zero()
                    || weight != weights[neighbor * count + particle]
                {
                    return Err(domain_error(
                        "linear spring weights must be finite, nonnegative, and symmetric",
                    ));
                }
                total = total + weight;
            }
            if !total.is_finite() {
                return Err(Error::new(
                    ErrorKind::Overflow,
                    "linear spring row stiffness is not representable",
                ));
            }
            weights[row + particle] = -total;
        }
        let mut acceleration = Matrix::declare(particles.clone(), particles.without_name())?
            .with_domain::<Real>()?
            .with_representation::<R>()?;
        acceleration.with_initializer(weights)?;
        let positions = Matrix::declare(particles.clone(), components.clone())?
            .with_domain::<Real>()?
            .with_representation::<R>()?;
        let velocities = Matrix::declare(particles, components)?
            .with_domain::<Real>()?
            .with_representation::<R>()?;
        let mut step = Scalar::declare()?
            .with_domain::<Real>()?
            .with_representation::<R>()?;
        step.with_initializer(time_step)?;
        Ok(Self {
            acceleration,
            positions,
            velocities,
            step,
        })
    }

    /// Attaches the initial position recipe in particle-by-component order.
    pub fn with_positions(&mut self, recipe: impl InitializerRecipe<Matrix>) -> Result<()> {
        self.positions.with_initializer(recipe)
    }

    /// Attaches the initial velocity recipe in particle-by-component order.
    pub fn with_velocities(&mut self, recipe: impl InitializerRecipe<Matrix>) -> Result<()> {
        self.velocities.with_initializer(recipe)
    }

    /// Identifies positions for typed observations and checkpoint binding.
    pub fn positions(&self) -> &Matrix {
        &self.positions
    }

    /// Identifies velocities for typed observations and checkpoint binding.
    pub fn velocities(&self) -> &Matrix {
        &self.velocities
    }

    /// Composes a timestep from ordinary portable operations on retained state.
    /// Backend selection belongs to the mathematical provider and execution context.
    pub fn evolution(&self) -> Result<UpdatePlan> {
        let acceleration = (&self.acceleration)
            .matrix_multiplication(&self.positions)
            .write_result_to(NewObject)?;
        let kick = acceleration
            .as_tensor()
            .scalar_multiplication(&self.step)
            .write_result_to(NewObject)?;
        let mut velocities = self.velocities.as_tensor().clone();
        let velocity = (&mut velocities)
            .tensor_addition(&kick)
            .write_result_to(ThisObject)?;
        let drift = (&velocities)
            .scalar_multiplication(&self.step)
            .write_result_to(NewObject)?;
        let mut positions = self.positions.as_tensor().clone();
        let position = (&mut positions)
            .tensor_addition(&drift)
            .write_result_to(ThisObject)?;
        // Retain the immutable inputs so all steps share their prepared owners
        // and any coherent device copies.
        Ok(UpdatePlan::ordered((velocity, position))
            .retain(&self.acceleration)
            .retain(&self.step)
            .retain(&self.positions)
            .retain(&self.velocities))
    }
}
