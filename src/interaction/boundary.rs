//! Finite continuous boxes; wrapping coordinates does not create periodic interactions.
use crate::{
    native::{Real, RealOperation, Values, domain_error, lower_real, require, same_axes},
    state::Particles,
};
use staged_math::{
    Result,
    domain::{Axis, Real as RealDomain},
    execution::Update,
    kernel::{KernelInputs, KernelOutputs, KernelPort, KernelUpdate},
    tensor::Vector,
};
/// Physical coordinate-boundary behavior.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundaryCondition {
    /// Clamp positions to the closed box, leaving velocity unchanged.
    Clamp,
    /// Wrap positions into [minimum, maximum), leaving velocity unchanged.
    Periodic,
    /// Reflect arbitrary overshoots elastically, including velocity orientation.
    Reflect,
}
/// Component-labelled box geometry and a chosen physical boundary rule.
pub struct BoxBoundary {
    minimum: Vector,
    maximum: Vector,
    condition: BoundaryCondition,
}
impl BoxBoundary {
    /// Declares component-wise box limits. Coordinates are initialized through math.
    pub fn declare(components: Axis, condition: BoundaryCondition) -> Result<Self> {
        Ok(Self {
            minimum: Vector::declare(components.clone())?.with_domain::<RealDomain>()?,
            maximum: Vector::declare(components)?.with_domain::<RealDomain>()?,
            condition,
        })
    }
    /// Lower bound in length units, ordered by the component axis.
    pub fn minimum(&self) -> &Vector {
        &self.minimum
    }
    /// Initialization and first-binding access to lower bounds.
    pub fn minimum_mut(&mut self) -> &mut Vector {
        &mut self.minimum
    }
    /// Upper bound in length units.
    pub fn maximum(&self) -> &Vector {
        &self.maximum
    }
    /// Initialization and first-binding access to upper bounds.
    pub fn maximum_mut(&mut self) -> &mut Vector {
        &mut self.maximum
    }
    /// Describes boundary enforcement for alive, nonrigid particles.
    /// Clamp/periodic conditions need positions and participation flags; reflection
    /// also reads and writes velocity. Unused particle roles need no initializer.
    ///
    /// Returns a deferred effect. Numerical state changes only when the composed run executes.
    pub fn enforce(&self, particles: &mut Particles) -> Result<Update> {
        particles.validate_schema()?;
        same_axes(
            self.minimum.axes(),
            std::slice::from_ref(particles.component_axis()),
        )?;
        let mut kernel = KernelUpdate::declare("particle box boundary")?;
        let position = kernel.read(particles.positions());
        let reflecting = self.condition == BoundaryCondition::Reflect;
        let velocity = reflecting.then(|| kernel.read(particles.velocities()));
        let alive = kernel.read(particles.alive());
        let rigid = kernel.read(particles.rigid());
        let minimum = kernel.read(&self.minimum);
        let maximum = kernel.read(&self.maximum);
        let next_position = kernel.write_result_to(particles.positions_mut());
        let next_velocity = reflecting.then(|| kernel.write_result_to(particles.velocities_mut()));
        require(
            &mut kernel,
            &position,
            &[&minimum, &maximum, &next_position],
        )?;
        for port in [&velocity, &next_velocity].into_iter().flatten() {
            require(&mut kernel, &position, &[port])?;
        }
        lower_real(
            kernel,
            position.clone(),
            BoundaryUpdate {
                position,
                velocity,
                alive,
                rigid,
                minimum,
                maximum,
                next_position,
                next_velocity,
                dimension: particles.component_axis().len(),
                condition: self.condition,
            },
        )
    }
}
/// Bound boundary operation, with no external mutable state.
#[derive(Clone)]
struct BoundaryUpdate {
    position: KernelPort,
    velocity: Option<KernelPort>,
    alive: KernelPort,
    rigid: KernelPort,
    minimum: KernelPort,
    maximum: KernelPort,
    next_position: KernelPort,
    next_velocity: Option<KernelPort>,
    dimension: usize,
    condition: BoundaryCondition,
}
/// Reduces an arbitrary finite overshoot without an unbounded bounce loop.
fn resolve<R: Real>(
    position: R,
    velocity: R,
    minimum: R,
    maximum: R,
    condition: BoundaryCondition,
) -> Result<(R, R)> {
    if maximum <= minimum {
        return Err(domain_error(
            "box limits must satisfy minimum < maximum on every component",
        ));
    }
    if condition == BoundaryCondition::Clamp {
        return Ok((position.max(minimum).min(maximum), velocity));
    }
    let width = maximum - minimum;
    width.validate()?;
    if condition == BoundaryCondition::Reflect && position >= minimum && position <= maximum {
        return Ok((position, velocity));
    }
    let period = if condition == BoundaryCondition::Reflect {
        width + width
    } else {
        width
    };
    period.validate()?;
    let remainder = |value: R| {
        let mut result = value % period;
        if result < R::zero() {
            result = result + period;
        }
        result
    };
    let shifted = position - minimum;
    let relative = if shifted.is_finite() {
        remainder(shifted)
    } else {
        remainder(remainder(position) - remainder(minimum))
    };
    relative.validate()?;
    if condition == BoundaryCondition::Periodic {
        let wrapped = minimum + relative;
        return Ok((if wrapped >= maximum { minimum } else { wrapped }, velocity));
    }
    let folded = if relative <= width {
        minimum + relative
    } else {
        maximum - (relative - width)
    };
    let flip = if position < minimum {
        relative >= width
    } else {
        relative > width || relative == R::zero()
    };
    Ok((
        folded.max(minimum).min(maximum),
        if flip { -velocity } else { velocity },
    ))
}
impl RealOperation for BoundaryUpdate {
    fn apply<R: Real>(
        &self,
        inputs: &KernelInputs<'_>,
        outputs: &mut KernelOutputs<'_>,
    ) -> Result<()> {
        let position = inputs.read::<R>(&self.position)?;
        let velocity = self
            .velocity
            .as_ref()
            .map(|port| inputs.read::<R>(port))
            .transpose()?;
        let native_velocity = velocity
            .as_ref()
            .and_then(|values| values.contiguous_values());
        let minimum = inputs.read::<R>(&self.minimum)?;
        let maximum = inputs.read::<R>(&self.maximum)?;
        let alive = inputs.read::<bool>(&self.alive)?;
        let rigid = inputs.read::<bool>(&self.rigid)?;
        if let (Some(position), Some(minimum), Some(maximum), Some(alive), Some(rigid)) = (
            position.contiguous_values(),
            minimum.contiguous_values(),
            maximum.contiguous_values(),
            alive.contiguous_values(),
            rigid.contiguous_values(),
        ) && (velocity.is_none() || native_velocity.is_some())
        {
            self.enforce_values::<R, _, _>(
                outputs,
                BoundaryReads {
                    position,
                    velocity: native_velocity,
                    minimum,
                    maximum,
                    alive,
                    rigid,
                },
            )
        } else {
            self.enforce_values::<R, _, _>(
                outputs,
                BoundaryReads {
                    position: &position,
                    velocity: velocity.as_ref(),
                    minimum: &minimum,
                    maximum: &maximum,
                    alive: &alive,
                    rigid: &rigid,
                },
            )
        }
    }
}
impl BoundaryUpdate {
    /// One physical update shared by contiguous slices and checked logical views.
    fn enforce_values<R: Real, V: Values<R>, B: Values<bool>>(
        &self,
        outputs: &mut KernelOutputs<'_>,
        reads: BoundaryReads<V, B>,
    ) -> Result<()> {
        let BoundaryReads {
            position,
            velocity,
            minimum,
            maximum,
            alive,
            rigid,
        } = reads;
        let old_velocity = |ordinal| {
            velocity
                .as_ref()
                .map(|values| values.get(ordinal))
                .transpose()
                .map(|value| value.unwrap_or_else(R::zero))
        };
        for component in 0..self.dimension {
            resolve(
                R::zero(),
                R::zero(),
                minimum.get(component)?,
                maximum.get(component)?,
                self.condition,
            )?;
        }
        outputs.write(&self.next_position, |result: &mut [R]| {
            for (ordinal, out) in result.iter_mut().enumerate() {
                let p = ordinal / self.dimension;
                let c = ordinal % self.dimension;
                *out = if alive.get(p)? && !rigid.get(p)? {
                    resolve(
                        position.get(ordinal)?,
                        old_velocity(ordinal)?,
                        minimum.get(c)?,
                        maximum.get(c)?,
                        self.condition,
                    )?
                    .0
                } else {
                    position.get(ordinal)?
                };
            }
            Ok(())
        })?;
        if let Some(destination) = &self.next_velocity {
            outputs.write(destination, |result: &mut [R]| {
                for (ordinal, out) in result.iter_mut().enumerate() {
                    let p = ordinal / self.dimension;
                    let c = ordinal % self.dimension;
                    *out = if alive.get(p)? && !rigid.get(p)? {
                        resolve(
                            position.get(ordinal)?,
                            old_velocity(ordinal)?,
                            minimum.get(c)?,
                            maximum.get(c)?,
                            self.condition,
                        )?
                        .1
                    } else {
                        old_velocity(ordinal)?
                    };
                }
                Ok(())
            })?;
        }
        Ok(())
    }
}

/// Same physical fields with statically selected addressing.
struct BoundaryReads<V, B> {
    position: V,
    velocity: Option<V>,
    minimum: V,
    maximum: V,
    alive: B,
    rigid: B,
}
