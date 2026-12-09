//! Ordered spring slots, with authoritative topology stored as mathematical objects.
#[cfg(not(feature = "cpu"))]
use crate::native::HostWorkspace;
use crate::{
    law::hooke_scale,
    native::{
        IntegerKind, PairValidation, Real, RealOperation, Values, domain_error, integer_kind,
        lower_real, require, same_axes, with_integer,
    },
    state::{ParticleSelection, Particles},
};
use num_traits::PrimInt;
use staged_math::{
    Result,
    domain::{Axis, Boolean, Integer, Real as RealDomain},
    execution::Update,
    kernel::{
        KernelBinding, KernelInputs, KernelOutputs, KernelPort, KernelUpdate, PreparedKernel,
    },
    scalar::{IntegerBounds, Representation, Scalar},
    tensor::{Tensor, Vector},
};
/// Fixed-capacity physical spring slots. Endpoint ordinals are explicit native
/// interoperability coordinates; particle and edge axes keep mathematical labels.
/// Active endpoints must be canonical (first < second), unique, and in range.
pub struct SpringNetwork {
    particles: Axis,
    /// Numerical slot history is private but checkpointed with every topology effect.
    pub(super) vacancies: Tensor,
    pub(super) vacancy_count: Scalar,
    pub(super) occupied_slots: Scalar,
    pub(super) topology_initialized: Scalar,
    endpoints: Tensor,
    stiffness: Vector,
    rest_length: Vector,
    active: Tensor,
    structural: Tensor,
    minimum: Vector,
    maximum: Vector,
    window: Tensor,
}
/// Read and edit accessors preserve the underlying math lifecycle without new setters.
macro_rules! role {
    ($field:ident,$edit:ident,$kind:ty,$doc:literal) => {
        #[doc=$doc]
        pub fn $field(&self) -> &$kind {
            &self.$field
        }
        #[doc=concat!("Initializer or explicit mathematical edit access to ",$doc)]
        pub fn $edit(&mut self) -> &mut $kind {
            &mut self.$field
        }
    };
}
impl SpringNetwork {
    /// Declares finite edge capacity without attaching numerical initializers.
    /// Initialize endpoint/law/flag roles immediately or in a late batch.
    /// Force operations do not require the structural flags used only by remodeling.
    pub fn declare(particles: Axis, edges: Axis) -> Result<Self> {
        let endpoints = Tensor::declare([edges.clone(), Axis::with_length(2)?])?
            .with_domain::<Integer>()?
            .with_integer_bounds(IntegerBounds::inclusive(
                0_u128..=particles.len().saturating_sub(1) as u128,
            )?)?;
        let active = Tensor::declare([edges.clone()])?.with_domain::<Boolean>()?;
        let structural = Tensor::declare([edges.clone()])?.with_domain::<Boolean>()?;
        let window = Tensor::declare([edges.clone()])?.with_domain::<Boolean>()?;
        let minimum = Vector::declare(edges.clone())?.with_domain::<RealDomain>()?;
        let maximum = Vector::declare(edges.clone())?.with_domain::<RealDomain>()?;
        // Library-owned bookkeeping has no user parameter or alternate setter.
        // Its first topology effect derives the occupied range from initialized flags.
        let mut vacancies = Tensor::declare([edges.clone()])?
            .with_domain::<Integer>()?
            .with_integer_bounds(IntegerBounds::inclusive(
                0_u128..=edges.len().saturating_sub(1) as u128,
            )?)?;
        vacancies.with_initializer(staged_math::initialization::zeros())?;
        let mut vacancy_count = Scalar::declare()?
            .with_integer_bounds(IntegerBounds::inclusive(0_u128..=edges.len() as u128)?)?;
        vacancy_count.with_initializer(staged_math::integer!(0))?;
        let mut occupied_slots = Scalar::declare()?
            .with_integer_bounds(IntegerBounds::inclusive(0_u128..=edges.len() as u128)?)?;
        occupied_slots.with_initializer(staged_math::integer!(0))?;
        let mut topology_initialized = Scalar::declare()?.with_domain::<Boolean>()?;
        topology_initialized.with_initializer(false)?;
        Ok(Self {
            particles,
            vacancies,
            vacancy_count,
            occupied_slots,
            topology_initialized,
            endpoints,
            stiffness: Vector::declare(edges.clone())?.with_domain::<RealDomain>()?,
            rest_length: Vector::declare(edges)?.with_domain::<RealDomain>()?,
            active,
            structural,
            minimum,
            maximum,
            window,
        })
    }
    /// The physical particle index set addressed by native endpoint ordinals.
    pub fn particle_axis(&self) -> &Axis {
        &self.particles
    }
    /// Zero-based native endpoint pairs on [edge, endpoint] axes, exactly represented.
    pub fn endpoint_ordinals(&self) -> &Tensor {
        &self.endpoints
    }
    /// Initialization/edit access to explicitly zero-based native endpoint pairs.
    pub fn endpoint_ordinals_mut(&mut self) -> &mut Tensor {
        &mut self.endpoints
    }
    role!(
        stiffness,
        stiffness_mut,
        Vector,
        "signed spring stiffness per edge."
    );
    role!(
        rest_length,
        rest_length_mut,
        Vector,
        "nonnegative unstretched length per edge."
    );
    role!(active, active_mut, Tensor, "Boolean active-slot flags.");
    role!(
        structural,
        structural_mut,
        Tensor,
        "Boolean structural-slot flags, protected from breaking."
    );
    role!(
        minimum,
        minimum_mut,
        Vector,
        "inclusive minimum active distance per edge."
    );
    role!(
        maximum,
        maximum_mut,
        Vector,
        "inclusive maximum active distance per edge."
    );
    role!(
        window,
        window_mut,
        Tensor,
        "Boolean flags enabling each edge's distance window."
    );
    /// Accumulates forces into existing acceleration in stable edge-slot order.
    /// Rigid endpoints exert forces but receive no acceleration increment. Tiny
    /// squared distances <= native epsilon have zero contribution, preserving PiP.
    ///
    /// Returns a deferred effect. Numerical state changes only when the composed run executes.
    pub fn accumulate_acceleration(
        &self,
        particles: &mut Particles,
        selection: ParticleSelection,
    ) -> Result<Update> {
        particles.validate_schema()?;
        same_axes(
            std::slice::from_ref(&self.particles),
            std::slice::from_ref(particles.particle_axis()),
        )?;
        self.validate_schema()?;
        let mut kernel = KernelUpdate::declare("ordered Hooke spring acceleration")?;
        let position = kernel.read(particles.positions());
        let acceleration = kernel.read(particles.accelerations());
        let inverse_mass = kernel.read(particles.inverse_masses());
        let alive = kernel.read(particles.alive());
        let rigid = kernel.read(particles.rigid());
        let endpoints = kernel.read(&self.endpoints);
        let stiffness = kernel.read(&self.stiffness);
        let rest_length = kernel.read(&self.rest_length);
        let active = kernel.read(&self.active);
        let minimum = kernel.read(&self.minimum);
        let maximum = kernel.read(&self.maximum);
        let window = kernel.read(&self.window);
        let result = kernel.write_result_to(particles.accelerations_mut());
        require(
            &mut kernel,
            &position,
            &[
                &acceleration,
                &inverse_mass,
                &stiffness,
                &rest_length,
                &minimum,
                &maximum,
                &result,
            ],
        )?;
        lower_real(
            kernel,
            position.clone(),
            SpringUpdate {
                position,
                acceleration,
                inverse_mass,
                alive,
                rigid,
                endpoints,
                stiffness,
                rest_length,
                active,
                minimum,
                maximum,
                window,
                result,
                dimension: particles.component_axis().len(),
                selection,
                kind: IntegerKind::Usize,
            },
        )
    }
    /// Rejects malformed raw math edits before a physical operation is declared.
    pub(super) fn validate_schema(&self) -> Result<()> {
        let axes = self.endpoints.axes();
        if axes.len() != 2 || axes[1].len() != 2 {
            return Err(domain_error(
                "spring endpoints require [edge, endpoint] axes with two endpoints",
            ));
        }
        for other in [
            self.stiffness.axes(),
            self.rest_length.axes(),
            self.active.axes(),
            self.structural.axes(),
            self.minimum.axes(),
            self.maximum.axes(),
            self.window.axes(),
        ] {
            same_axes(&axes[..1], other)?;
        }
        Ok(())
    }
}
/// Complete represented spring accumulation.
#[derive(Clone)]
struct SpringUpdate {
    position: KernelPort,
    acceleration: KernelPort,
    inverse_mass: KernelPort,
    alive: KernelPort,
    rigid: KernelPort,
    endpoints: KernelPort,
    stiffness: KernelPort,
    rest_length: KernelPort,
    active: KernelPort,
    minimum: KernelPort,
    maximum: KernelPort,
    window: KernelPort,
    result: KernelPort,
    dimension: usize,
    selection: ParticleSelection,
    kind: IntegerKind,
}
impl RealOperation for SpringUpdate {
    fn bind(&mut self, binding: &KernelBinding) -> Result<()> {
        self.kind = integer_kind(binding.argument(&self.endpoints)?)?;
        Ok(())
    }
    fn prepare<R: Real>(self) -> PreparedKernel {
        PreparedKernel::new(move |initial| {
            let slots = initial.read::<bool>(&self.active)?.len();
            let mut cache = PairValidation::allocate(initial.context(), slots)?;
            let operation = self.clone();
            Ok(
                move |inputs: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                    let cache = inputs
                        .context()
                        .host_mut(&mut cache)
                        .map_err(crate::native::execution_error)?;
                    with_integer!(operation.kind, Endpoint, {
                        operation.typed::<R, Endpoint>(inputs, outputs, cache)
                    })
                },
            )
        })
    }
    fn apply<R: Real>(
        &self,
        inputs: &KernelInputs<'_>,
        outputs: &mut KernelOutputs<'_>,
    ) -> Result<()> {
        let mut cache =
            PairValidation::allocate(inputs.context(), inputs.read::<bool>(&self.active)?.len())?;
        let cache = inputs
            .context()
            .host_mut(&mut cache)
            .map_err(crate::native::execution_error)?;
        with_integer!(self.kind, Endpoint, {
            self.typed::<R, Endpoint>(inputs, outputs, cache)
        })
    }
}
impl SpringUpdate {
    /// Dispatch-free edge traversal, retaining full-width endpoint integers until validation.
    fn typed<R: Real, E: PrimInt + staged_math::scalar::Representation>(
        &self,
        inputs: &KernelInputs<'_>,
        outputs: &mut KernelOutputs<'_>,
        cache: &mut PairValidation,
    ) -> Result<()> {
        let position = inputs.read::<R>(&self.position)?;
        let acceleration = inputs.read::<R>(&self.acceleration)?;
        let inverse_mass = inputs.read::<R>(&self.inverse_mass)?;
        let alive = inputs.read::<bool>(&self.alive)?;
        let rigid = inputs.read::<bool>(&self.rigid)?;
        let endpoints = inputs.read::<E>(&self.endpoints)?;
        let stiffness = inputs.read::<R>(&self.stiffness)?;
        let rest_length = inputs.read::<R>(&self.rest_length)?;
        let active = inputs.read::<bool>(&self.active)?;
        let minimum = inputs.read::<R>(&self.minimum)?;
        let maximum = inputs.read::<R>(&self.maximum)?;
        let window = inputs.read::<bool>(&self.window)?;
        // Choose native slices once, without duplicating the physical algorithm.
        // Every other layout retains the same checked logical reads.
        if let (
            Some(position),
            Some(acceleration),
            Some(inverse_mass),
            Some(alive),
            Some(rigid),
            Some(endpoints),
            Some(stiffness),
            Some(rest_length),
            Some(active),
            Some(minimum),
            Some(maximum),
            Some(window),
        ) = (
            position.contiguous_values(),
            acceleration.contiguous_values(),
            inverse_mass.contiguous_values(),
            alive.contiguous_values(),
            rigid.contiguous_values(),
            endpoints.contiguous_values(),
            stiffness.contiguous_values(),
            rest_length.contiguous_values(),
            active.contiguous_values(),
            minimum.contiguous_values(),
            maximum.contiguous_values(),
            window.contiguous_values(),
        ) {
            self.accumulate::<R, E, _, _, _>(
                inputs,
                outputs,
                cache,
                SpringReads {
                    position,
                    acceleration,
                    inverse_mass,
                    alive,
                    rigid,
                    endpoints,
                    stiffness,
                    rest_length,
                    active,
                    minimum,
                    maximum,
                    window,
                },
            )
        } else {
            self.accumulate::<R, E, _, _, _>(
                inputs,
                outputs,
                cache,
                SpringReads {
                    position: &position,
                    acceleration: &acceleration,
                    inverse_mass: &inverse_mass,
                    alive: &alive,
                    rigid: &rigid,
                    endpoints: &endpoints,
                    stiffness: &stiffness,
                    rest_length: &rest_length,
                    active: &active,
                    minimum: &minimum,
                    maximum: &maximum,
                    window: &window,
                },
            )
        }
    }

    /// One edge fold for native slices and logical views; order is identical.
    fn accumulate<R, E, V, B, I>(
        &self,
        inputs: &KernelInputs<'_>,
        outputs: &mut KernelOutputs<'_>,
        cache: &mut PairValidation,
        reads: SpringReads<V, B, I>,
    ) -> Result<()>
    where
        R: Real,
        E: PrimInt + Representation,
        V: Values<R>,
        B: Values<bool>,
        I: Values<E>,
    {
        let SpringReads {
            position,
            acceleration,
            inverse_mass,
            alive,
            rigid,
            endpoints,
            stiffness,
            rest_length,
            active,
            minimum,
            maximum,
            window,
        } = reads;
        for entry in 0..inverse_mass.logical_len() {
            let mass = inverse_mass.get(entry)?;
            if mass < R::zero() {
                return Err(domain_error(
                    "spring acceleration requires nonnegative inverse masses",
                ));
            }
        }
        // Validate every active connection before force assembly. Inactive slots
        // may retain padding endpoints and do not describe a physical connection.
        let endpoint = |edge: usize, side: usize| -> Result<usize> {
            endpoints
                .get(edge * 2 + side)?
                .to_usize()
                .filter(|&x| x < inverse_mass.logical_len())
                .ok_or_else(|| {
                    domain_error(format!(
                        "spring edge at native ordinal {edge} (zero-based) has an endpoint outside its particle domain"
                    ))
                })
        };
        let pair_at = |edge| {
            if active.get(edge)? {
                Ok(Some([endpoint(edge, 0)?, endpoint(edge, 1)?]))
            } else {
                Ok(None)
            }
        };
        if let (Some(endpoints), Some(active)) =
            (endpoints.contiguous_values(), active.contiguous_values())
        {
            cache.check_native(inputs.context(), endpoints, active, pair_at)?;
        } else {
            cache.check(inputs.context(), active.logical_len(), pair_at)?;
        }
        outputs.write(&self.result, |result: &mut [R]| {
            acceleration.copy_to(result)?;
            for edge in 0..active.logical_len() {
                if !active.get(edge)? {
                    continue;
                }
                // These domain checks precede any public write: this entire
                // fold builds one private result. Keep them before selection so
                // invalid active laws are rejected even on dead/rigid endpoints.
                if rest_length.get(edge)? < R::zero() {
                    return Err(domain_error("spring rest length must be nonnegative"));
                }
                if window.get(edge)?
                    && (minimum.get(edge)? < R::zero() || maximum.get(edge)? < minimum.get(edge)?)
                {
                    return Err(domain_error(
                        "spring distance window must satisfy 0 <= minimum <= maximum",
                    ));
                }
                let [first, second] = cache.validated_pair(edge)?;
                if self.selection == ParticleSelection::Alive
                    && (!alive.get(first)? || !alive.get(second)?)
                {
                    continue;
                }
                let mut squared = R::zero();
                for component in 0..self.dimension {
                    let delta = position.get(first * self.dimension + component)?
                        - position.get(second * self.dimension + component)?;
                    squared = squared + delta * delta;
                }
                squared.validate()?;
                if window.get(edge)? {
                    let distance = squared.sqrt();
                    if distance < minimum.get(edge)? || distance > maximum.get(edge)? {
                        continue;
                    }
                }
                let scale = hooke_scale(squared, stiffness.get(edge)?, rest_length.get(edge)?)?;
                let first_rigid = rigid.get(first)?;
                let second_rigid = rigid.get(second)?;
                let first_mass = inverse_mass.get(first)?;
                let second_mass = inverse_mass.get(second)?;
                for component in 0..self.dimension {
                    let a = first * self.dimension + component;
                    let b = second * self.dimension + component;
                    let force = (position.get(a)? - position.get(b)?) * scale;
                    if first_rigid && second_rigid {
                        // No destination would expose an invalid unused force.
                        force.validate()?;
                    }
                    // These destinations are only updated by addition/subtraction.
                    // A nonfinite partial value cannot become finite later; the
                    // closed producer validates the complete result before any
                    // publication. An infinite force times zero is NaN as well.
                    if !first_rigid {
                        result[a] = result[a] + force * first_mass;
                    }
                    if !second_rigid {
                        result[b] = result[b] - force * second_mass;
                    }
                }
            }
            Ok(())
        })
    }
}

/// The represented fields vary only in addressing, never in numerical meaning.
struct SpringReads<V, B, I> {
    position: V,
    acceleration: V,
    inverse_mass: V,
    alive: B,
    rigid: B,
    endpoints: I,
    stiffness: V,
    rest_length: V,
    active: B,
    minimum: V,
    maximum: V,
    window: B,
}
