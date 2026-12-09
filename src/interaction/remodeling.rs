//! Finite-capacity spring breaking/healing with rebuilt mathematical neighbor cells.
#[cfg(not(feature = "cpu"))]
use crate::native::HostWorkspace;
use crate::{
    interaction::SpringNetwork,
    native::{
        IntegerKind, Real, RealOperation, domain_error, execution_error, integer_kind, lower_real,
        require, same_axes, with_integer,
    },
    state::Particles,
};
use num_traits::PrimInt;
use staged_math::{
    Result,
    domain::Real as RealDomain,
    execution::Update,
    kernel::{KernelBinding, KernelInputs, KernelOutputs, KernelPort, KernelUpdate},
    scalar::{Representation, Scalar},
    tensor::Vector,
};
/// Reusable distance-based breaking/healing rule. Structural edges are protected;
/// healing never connects dead or rigid particles. Capacity exhaustion errors.
pub struct SpringRemodeling {
    break_distance: Scalar,
    healing_radius: Scalar,
    healing_stiffness: Scalar,
    rest_length_scale: Scalar,
    search_bounds: Option<(Vector, Vector)>,
}
/// Exposes only mathematical parameter handles, retaining one initializer mechanism.
macro_rules! parameter {
    ($field:ident,$edit:ident,$doc:literal) => {
        #[doc=$doc]
        pub fn $field(&self) -> &Scalar {
            &self.$field
        }
        #[doc=concat!("Initializer and first-binding access to ",$doc)]
        pub fn $edit(&mut self) -> &mut Scalar {
            &mut self.$field
        }
    };
}
impl SpringRemodeling {
    /// Declares uninitialized physical rule parameters; no topology or cache is built.
    pub fn declare() -> Result<Self> {
        Ok(Self {
            break_distance: Scalar::declare()?.with_domain::<RealDomain>()?,
            healing_radius: Scalar::declare()?.with_domain::<RealDomain>()?,
            healing_stiffness: Scalar::declare()?.with_domain::<RealDomain>()?,
            rest_length_scale: Scalar::declare()?.with_domain::<RealDomain>()?,
            search_bounds: None,
        })
    }
    /// Uses existing mathematical box bounds for spatial cells and deterministic
    /// pair order. This attaches dependencies, not numbers or an alternate initializer.
    /// Without explicit bounds, the search box follows the current position extent.
    pub fn with_search_bounds(mut self, minimum: &Vector, maximum: &Vector) -> Result<Self> {
        if self.search_bounds.is_some() {
            return Err(domain_error("spring search bounds are already attached"));
        }
        same_axes(minimum.axes(), maximum.axes())?;
        self.search_bounds = Some((minimum.clone(), maximum.clone()));
        Ok(self)
    }
    parameter!(
        break_distance,
        break_distance_mut,
        "positive breaking distance in length units."
    );
    parameter!(
        healing_radius,
        healing_radius_mut,
        "positive healing search radius in length units."
    );
    parameter!(
        healing_stiffness,
        healing_stiffness_mut,
        "signed stiffness assigned to new connections."
    );
    parameter!(
        rest_length_scale,
        rest_length_scale_mut,
        "nonnegative scale multiplying the current separation for a new rest length."
    );
    /// Breaks nonstructural edges beyond the breaking distance or at distances <=
    /// native epsilon, then heals eligible pairs in deterministic spatial-cell order.
    /// Rebuilds derived cells from current positions on every call, including restore.
    ///
    /// Returns a deferred effect. Numerical state changes only when the composed run executes.
    pub fn apply(&self, particles: &Particles, springs: &mut SpringNetwork) -> Result<Update> {
        particles.validate_schema()?;
        springs.validate_schema()?;
        same_axes(
            std::slice::from_ref(particles.particle_axis()),
            std::slice::from_ref(springs.particle_axis()),
        )?;
        let mut kernel = KernelUpdate::declare("spring breaking and neighbor healing")?;
        let position = kernel.read(particles.positions());
        let alive = kernel.read(particles.alive());
        let rigid = kernel.read(particles.rigid());
        let endpoints = kernel.read(springs.endpoint_ordinals());
        let stiffness = kernel.read(springs.stiffness());
        let rest_length = kernel.read(springs.rest_length());
        let active = kernel.read(springs.active());
        let structural = kernel.read(springs.structural());
        let window = kernel.read(springs.window());
        let break_distance = kernel.read(&self.break_distance);
        let healing_radius = kernel.read(&self.healing_radius);
        let healing_stiffness = kernel.read(&self.healing_stiffness);
        let rest_length_scale = kernel.read(&self.rest_length_scale);
        let search_bounds = if let Some((minimum, maximum)) = &self.search_bounds {
            same_axes(
                minimum.axes(),
                std::slice::from_ref(particles.component_axis()),
            )?;
            let minimum = kernel.read(minimum);
            let maximum = kernel.read(maximum);
            require(&mut kernel, &position, &[&minimum, &maximum])?;
            Some((minimum, maximum))
        } else {
            None
        };
        let next_endpoints = kernel.write_result_to(springs.endpoint_ordinals_mut());
        let next_stiffness = kernel.write_result_to(springs.stiffness_mut());
        let next_rest_length = kernel.write_result_to(springs.rest_length_mut());
        let next_active = kernel.write_result_to(springs.active_mut());
        let next_window = kernel.write_result_to(springs.window_mut());
        require(
            &mut kernel,
            &position,
            &[
                &stiffness,
                &rest_length,
                &break_distance,
                &healing_radius,
                &healing_stiffness,
                &rest_length_scale,
                &next_stiffness,
                &next_rest_length,
            ],
        )?;
        kernel.require_same_representation(&endpoints, &next_endpoints)?;
        lower_real(
            kernel,
            position.clone(),
            Remodel {
                position,
                alive,
                rigid,
                endpoints,
                stiffness,
                rest_length,
                active,
                structural,
                window,
                break_distance,
                healing_radius,
                healing_stiffness,
                rest_length_scale,
                next_endpoints,
                next_stiffness,
                next_rest_length,
                next_active,
                next_window,
                search_bounds,
                dimension: particles.component_axis().len(),
                kind: IntegerKind::Usize,
            },
        )
    }
}
/// Port signature of the complete coupled topology/law change.
#[derive(Clone)]
struct Remodel {
    position: KernelPort,
    alive: KernelPort,
    rigid: KernelPort,
    endpoints: KernelPort,
    stiffness: KernelPort,
    rest_length: KernelPort,
    active: KernelPort,
    structural: KernelPort,
    window: KernelPort,
    break_distance: KernelPort,
    healing_radius: KernelPort,
    healing_stiffness: KernelPort,
    rest_length_scale: KernelPort,
    next_endpoints: KernelPort,
    next_stiffness: KernelPort,
    next_rest_length: KernelPort,
    next_active: KernelPort,
    next_window: KernelPort,
    search_bounds: Option<(KernelPort, KernelPort)>,
    dimension: usize,
    kind: IntegerKind,
}
impl RealOperation for Remodel {
    fn bind(&mut self, binding: &KernelBinding) -> Result<()> {
        self.kind = integer_kind(binding.argument(&self.endpoints)?)?;
        Ok(())
    }
    fn apply<R: Real>(
        &self,
        inputs: &KernelInputs<'_>,
        outputs: &mut KernelOutputs<'_>,
    ) -> Result<()> {
        with_integer!(self.kind, Endpoint, {
            self.typed::<R, Endpoint>(inputs, outputs)
        })
    }
}
impl Remodel {
    /// Keeps topology and constitutive state in admitted private buffers until validated.
    fn typed<R: Real, E: PrimInt + Representation>(
        &self,
        inputs: &KernelInputs<'_>,
        outputs: &mut KernelOutputs<'_>,
    ) -> Result<()> {
        let position = inputs.read::<R>(&self.position)?;
        let alive = inputs.read::<bool>(&self.alive)?;
        let rigid = inputs.read::<bool>(&self.rigid)?;
        let endpoints = inputs.read::<E>(&self.endpoints)?;
        let stiffness = inputs.read::<R>(&self.stiffness)?;
        let rest_length = inputs.read::<R>(&self.rest_length)?;
        let active = inputs.read::<bool>(&self.active)?;
        let structural = inputs.read::<bool>(&self.structural)?;
        let window = inputs.read::<bool>(&self.window)?;
        let breaking = inputs.read::<R>(&self.break_distance)?.get(0)?;
        let radius = inputs.read::<R>(&self.healing_radius)?.get(0)?;
        let new_stiffness = inputs.read::<R>(&self.healing_stiffness)?.get(0)?;
        let rest_scale = inputs.read::<R>(&self.rest_length_scale)?.get(0)?;
        if breaking <= R::zero() || radius <= R::zero() || rest_scale < R::zero() {
            return Err(domain_error(
                "breaking/healing distances must be positive and rest-length scale nonnegative",
            ));
        }
        let edges = active.len();
        let bytes = edges
            .checked_mul(
                2 * std::mem::size_of::<E>()
                    + 2 * std::mem::size_of::<R>()
                    + 2 * std::mem::size_of::<bool>(),
            )
            .and_then(|n| n.checked_add(position.len().checked_mul(std::mem::size_of::<R>())?))
            .ok_or_else(|| domain_error("spring remodeling workspace overflow"))?;
        let mut workspace = inputs
            .context()
            .allocate_host(bytes, || {
                Ok((
                    vec![E::zero(); edges * 2],
                    vec![R::zero(); edges],
                    vec![R::zero(); edges],
                    vec![false; edges],
                    vec![false; edges],
                    vec![R::zero(); position.len()],
                ))
            })
            .map_err(execution_error)?;
        let (new_endpoints, stiffnesses, rests, flags, windows, positions) = inputs
            .context()
            .host_mut(&mut workspace)
            .map_err(execution_error)?;
        for (out, value) in new_endpoints.iter_mut().zip(endpoints.iter()) {
            *out = value;
        }
        for (out, value) in stiffnesses.iter_mut().zip(stiffness.iter()) {
            *out = value;
        }
        for (out, value) in rests.iter_mut().zip(rest_length.iter()) {
            *out = value;
        }
        for (out, value) in flags.iter_mut().zip(active.iter()) {
            *out = value;
        }
        for (out, value) in windows.iter_mut().zip(window.iter()) {
            *out = value;
        }
        for (out, value) in positions.iter_mut().zip(position.iter()) {
            *out = value;
        }
        let endpoint = |value: E| {
            value
                .to_usize()
                .filter(|&i| i < alive.len())
                .ok_or_else(|| {
                    domain_error("spring remodeling endpoint is outside the particle domain")
                })
        };
        let distance = |a: usize, b: usize| -> Result<R> {
            let mut squared = R::zero();
            for c in 0..self.dimension {
                let delta = positions[a * self.dimension + c] - positions[b * self.dimension + c];
                squared = squared + delta * delta;
            }
            squared.validate()?;
            Ok(squared.sqrt())
        };
        for edge in 0..edges {
            if !flags[edge] {
                continue;
            }
            let a = endpoint(new_endpoints[edge * 2])?;
            let b = endpoint(new_endpoints[edge * 2 + 1])?;
            if a >= b {
                return Err(domain_error(
                    "spring remodeling requires canonical non-self endpoints",
                ));
            }
            for earlier in 0..edge {
                if active.get(earlier)?
                    && new_endpoints[earlier * 2] == new_endpoints[edge * 2]
                    && new_endpoints[earlier * 2 + 1] == new_endpoints[edge * 2 + 1]
                {
                    return Err(domain_error("duplicate active spring connection"));
                }
            }
            if rests[edge] < R::zero() {
                return Err(domain_error(
                    "active spring rest length must be nonnegative",
                ));
            }
            if !structural.get(edge)? {
                let length = distance(a, b)?;
                if length <= R::epsilon() || length > breaking {
                    flags[edge] = false;
                }
            }
        }
        let search_bounds = self
            .search_bounds
            .as_ref()
            .map(|(minimum, maximum)| -> Result<_> {
                Ok((inputs.read::<R>(minimum)?, inputs.read::<R>(maximum)?))
            })
            .transpose()?;
        let search_bounds = search_bounds
            .as_ref()
            .map(|(minimum, maximum)| (minimum, maximum));
        R::visit_candidates(
            inputs,
            positions,
            self.dimension,
            radius,
            search_bounds,
            |a, b| {
                if !alive.get(a)? || !alive.get(b)? || rigid.get(a)? || rigid.get(b)? {
                    return Ok(());
                }
                let length = distance(a, b)?;
                if length <= R::epsilon() || length > radius {
                    return Ok(());
                }
                let first = E::from(a).ok_or_else(|| {
                    domain_error("healing endpoint exceeds its fixed representation")
                })?;
                let second = E::from(b).ok_or_else(|| {
                    domain_error("healing endpoint exceeds its fixed representation")
                })?;
                if (0..edges).any(|edge| {
                    flags[edge]
                        && new_endpoints[edge * 2] == first
                        && new_endpoints[edge * 2 + 1] == second
                }) {
                    return Ok(());
                }
                let free = (0..edges)
                    .find(|&edge| !flags[edge] && !structural.get(edge).unwrap_or(true))
                    .ok_or_else(|| {
                        domain_error("spring healing exceeded the declared edge capacity")
                    })?;
                new_endpoints[free * 2] = first;
                new_endpoints[free * 2 + 1] = second;
                stiffnesses[free] = new_stiffness;
                rests[free] = length * rest_scale;
                rests[free].validate()?;
                flags[free] = true;
                windows[free] = false;
                Ok(())
            },
        )?;
        outputs.write(&self.next_endpoints, |out: &mut [E]| {
            out.copy_from_slice(new_endpoints);
            Ok(())
        })?;
        outputs.write(&self.next_stiffness, |out: &mut [R]| {
            out.copy_from_slice(stiffnesses);
            Ok(())
        })?;
        outputs.write(&self.next_rest_length, |out: &mut [R]| {
            out.copy_from_slice(rests);
            Ok(())
        })?;
        outputs.write(&self.next_active, |out: &mut [bool]| {
            out.copy_from_slice(flags);
            Ok(())
        })?;
        outputs.write(&self.next_window, |out: &mut [bool]| {
            out.copy_from_slice(windows);
            Ok(())
        })
    }
}
