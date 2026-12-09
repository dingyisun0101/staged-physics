//! Finite-capacity spring breaking/healing with rebuilt mathematical neighbor cells.
#[cfg(not(feature = "cpu"))]
use crate::native::HostWorkspace;
use crate::{
    interaction::SpringNetwork,
    native::{
        IntegerKind, PairValidation, Real, RealOperation, Values, domain_error, execution_error,
        integer_kind, lower_real, read_counter, require, same_axes, with_integer, write_counter,
    },
    state::Particles,
};
use num_traits::{PrimInt, ToPrimitive};
use staged_math::{
    Result,
    domain::Real as RealDomain,
    execution::Update,
    kernel::{
        KernelBinding, KernelInputs, KernelOutputs, KernelPort, KernelUpdate, PreparedKernel,
    },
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
    /// Modifies this declaration in place; no independent rule or numerical value is returned.
    pub fn with_search_bounds(&mut self, minimum: &Vector, maximum: &Vector) -> Result<()> {
        if self.search_bounds.is_some() {
            return Err(domain_error("spring search bounds are already attached"));
        }
        same_axes(minimum.axes(), maximum.axes())?;
        self.search_bounds = Some((minimum.clone(), maximum.clone()));
        Ok(())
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
    /// Describes removal of stretched or coincident nonstructural connections.
    /// Only the breaking-distance parameter is required; no healing search runs.
    /// Returns a deferred effect; numerical values change when the run executes.
    pub fn break_springs(
        &self,
        particles: &Particles,
        springs: &mut SpringNetwork,
    ) -> Result<Update> {
        self.update(particles, springs, false)
    }
    /// Describes formation of eligible connections in deterministic spatial-cell order.
    /// Only the three healing parameters are required. Existing connections persist.
    /// Returns a deferred effect; numerical values change when the run executes.
    pub fn heal_springs(
        &self,
        particles: &Particles,
        springs: &mut SpringNetwork,
    ) -> Result<Update> {
        self.update(particles, springs, true)
    }
    /// Builds one independent topology action; callers explicitly compose its order.
    fn update(
        &self,
        particles: &Particles,
        springs: &mut SpringNetwork,
        healing: bool,
    ) -> Result<Update> {
        particles.validate_schema()?;
        springs.validate_schema()?;
        same_axes(
            std::slice::from_ref(particles.particle_axis()),
            std::slice::from_ref(springs.particle_axis()),
        )?;
        let mut kernel = KernelUpdate::declare(if healing {
            "neighbor spring healing"
        } else {
            "distance-based spring breaking"
        })?;
        let position = kernel.read(particles.positions());
        let alive = kernel.read(particles.alive());
        let rigid = kernel.read(particles.rigid());
        let endpoints = kernel.read(springs.endpoint_ordinals());
        let stiffness = kernel.read(springs.stiffness());
        let rest_length = kernel.read(springs.rest_length());
        let active = kernel.read(springs.active());
        let structural = kernel.read(springs.structural());
        let window = kernel.read(springs.window());
        let vacancies = kernel.read(&springs.vacancies);
        let vacancy_count = kernel.read(&springs.vacancy_count);
        let occupied_slots = kernel.read(&springs.occupied_slots);
        let initialized = kernel.read(&springs.topology_initialized);
        let break_distance = (!healing).then(|| kernel.read(&self.break_distance));
        let healing_radius = healing.then(|| kernel.read(&self.healing_radius));
        let healing_stiffness = healing.then(|| kernel.read(&self.healing_stiffness));
        let rest_length_scale = healing.then(|| kernel.read(&self.rest_length_scale));
        let search_bounds =
            if let Some((minimum, maximum)) = self.search_bounds.as_ref().filter(|_| healing) {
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
        let next_endpoints =
            healing.then(|| kernel.write_result_to(springs.endpoint_ordinals_mut()));
        let next_stiffness = healing.then(|| kernel.write_result_to(springs.stiffness_mut()));
        let next_rest_length = healing.then(|| kernel.write_result_to(springs.rest_length_mut()));
        let next_active = kernel.write_result_to(springs.active_mut());
        let next_window = healing.then(|| kernel.write_result_to(springs.window_mut()));
        let next_vacancies = kernel.write_result_to(&mut springs.vacancies);
        let next_vacancy_count = kernel.write_result_to(&mut springs.vacancy_count);
        let next_occupied_slots = kernel.write_result_to(&mut springs.occupied_slots);
        let next_initialized = kernel.write_result_to(&mut springs.topology_initialized);
        require(&mut kernel, &position, &[&stiffness, &rest_length])?;
        for parameter in [
            &break_distance,
            &healing_radius,
            &healing_stiffness,
            &rest_length_scale,
        ]
        .into_iter()
        .flatten()
        {
            require(&mut kernel, &position, &[parameter])?;
        }
        for result in [&next_stiffness, &next_rest_length].into_iter().flatten() {
            require(&mut kernel, &position, &[result])?;
        }
        if let Some(result) = &next_endpoints {
            kernel.require_same_representation(&endpoints, result)?;
        }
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
                vacancies,
                vacancy_count,
                occupied_slots,
                initialized,
                next_vacancies,
                next_vacancy_count,
                next_occupied_slots,
                next_initialized,
                vacancy_kind: IntegerKind::Usize,
                count_kind: IntegerKind::Usize,
                dimension: particles.component_axis().len(),
                kind: IntegerKind::Usize,
            },
        )
    }
}
/// Breaking writes only activity/history; healing additionally writes endpoints/laws.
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
    break_distance: Option<KernelPort>,
    healing_radius: Option<KernelPort>,
    healing_stiffness: Option<KernelPort>,
    rest_length_scale: Option<KernelPort>,
    next_endpoints: Option<KernelPort>,
    next_stiffness: Option<KernelPort>,
    next_rest_length: Option<KernelPort>,
    next_active: KernelPort,
    next_window: Option<KernelPort>,
    search_bounds: Option<(KernelPort, KernelPort)>,
    dimension: usize,
    kind: IntegerKind,
    vacancies: KernelPort,
    vacancy_count: KernelPort,
    occupied_slots: KernelPort,
    initialized: KernelPort,
    next_vacancies: KernelPort,
    next_vacancy_count: KernelPort,
    next_occupied_slots: KernelPort,
    next_initialized: KernelPort,
    vacancy_kind: IntegerKind,
    count_kind: IntegerKind,
}
impl RealOperation for Remodel {
    fn bind(&mut self, binding: &KernelBinding) -> Result<()> {
        self.kind = integer_kind(binding.argument(&self.endpoints)?)?;
        self.vacancy_kind = integer_kind(binding.argument(&self.vacancies)?)?;
        self.count_kind = integer_kind(binding.argument(&self.vacancy_count)?)?;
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
impl Remodel {
    /// Keeps topology and constitutive state in admitted private buffers until validated.
    fn typed<R: Real, E: PrimInt + Representation>(
        &self,
        inputs: &KernelInputs<'_>,
        outputs: &mut KernelOutputs<'_>,
        cache: &mut PairValidation,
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
        // Select native slices once; every other representation uses the same
        // remodeling algorithm through checked mathematical logical addressing.
        if let (
            Some(position),
            Some(alive),
            Some(rigid),
            Some(endpoints),
            Some(stiffness),
            Some(rest_length),
            Some(active),
            Some(structural),
            Some(window),
        ) = (
            position.contiguous_values(),
            alive.contiguous_values(),
            rigid.contiguous_values(),
            endpoints.contiguous_values(),
            stiffness.contiguous_values(),
            rest_length.contiguous_values(),
            active.contiguous_values(),
            structural.contiguous_values(),
            window.contiguous_values(),
        ) {
            self.remodel::<R, E, _, _, _>(
                inputs,
                outputs,
                cache,
                RemodelReads {
                    position,
                    alive,
                    rigid,
                    endpoints,
                    stiffness,
                    rest_length,
                    active,
                    structural,
                    window,
                },
            )
        } else {
            self.remodel::<R, E, _, _, _>(
                inputs,
                outputs,
                cache,
                RemodelReads {
                    position: &position,
                    alive: &alive,
                    rigid: &rigid,
                    endpoints: &endpoints,
                    stiffness: &stiffness,
                    rest_length: &rest_length,
                    active: &active,
                    structural: &structural,
                    window: &window,
                },
            )
        }
    }
    /// One model-preserving transition over borrowed dense or logical sources.
    fn remodel<R, E, V, B, I>(
        &self,
        inputs: &KernelInputs<'_>,
        outputs: &mut KernelOutputs<'_>,
        cache: &mut PairValidation,
        reads: RemodelReads<V, B, I>,
    ) -> Result<()>
    where
        R: Real,
        E: PrimInt + Representation,
        V: Values<R>,
        B: Values<bool>,
        I: Values<E>,
    {
        let RemodelReads {
            position,
            alive,
            rigid,
            endpoints,
            stiffness,
            rest_length,
            active,
            structural,
            window,
        } = reads;
        let read_parameter = |port: &Option<KernelPort>| {
            port.as_ref()
                .map(|port| inputs.read::<R>(port)?.get(0))
                .transpose()
        };
        let breaking = read_parameter(&self.break_distance)?;
        let radius = read_parameter(&self.healing_radius)?;
        let new_stiffness = read_parameter(&self.healing_stiffness)?.unwrap_or_else(R::zero);
        let rest_scale = read_parameter(&self.rest_length_scale)?.unwrap_or_else(R::zero);
        if breaking.is_some_and(|value| value <= R::zero())
            || radius.is_some_and(|value| value <= R::zero())
            || rest_scale < R::zero()
        {
            return Err(domain_error(
                "breaking/healing distances must be positive and rest-length scale nonnegative",
            ));
        }
        let edges = active.logical_len();
        let bytes = edges
            .checked_mul(
                2 * std::mem::size_of::<E>()
                    + 2 * std::mem::size_of::<R>()
                    + 3 * std::mem::size_of::<bool>()
                    + std::mem::size_of::<usize>(),
            )
            .and_then(|n| {
                n.checked_add(
                    position
                        .logical_len()
                        .checked_mul(std::mem::size_of::<R>())?,
                )
            })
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
                    vec![R::zero(); position.logical_len()],
                    Vec::<usize>::with_capacity(edges),
                    vec![false; edges],
                ))
            })
            .map_err(execution_error)?;
        let (new_endpoints, stiffnesses, rests, flags, windows, positions, free_slots, seen) =
            inputs
                .context()
                .host_mut(&mut workspace)
                .map_err(execution_error)?;
        endpoints.copy_to(new_endpoints)?;
        stiffness.copy_to(stiffnesses)?;
        rest_length.copy_to(rests)?;
        active.copy_to(flags)?;
        window.copy_to(windows)?;
        position.copy_to(positions)?;
        let initialized = inputs.read::<bool>(&self.initialized)?.get(0)?;
        let mut occupied = if initialized {
            usize::try_from(read_counter(inputs, &self.occupied_slots, self.count_kind)?)
                .map_err(|_| domain_error("spring occupied range exceeds native addressing"))?
        } else {
            0
        };
        let old_count = if initialized {
            usize::try_from(read_counter(inputs, &self.vacancy_count, self.count_kind)?)
                .map_err(|_| domain_error("spring vacancy count exceeds native addressing"))?
        } else {
            0
        };
        if occupied > edges || old_count > occupied {
            return Err(domain_error(
                "spring vacancy history exceeds declared capacity",
            ));
        }
        if initialized && old_count > 0 {
            with_integer!(self.vacancy_kind, Vacancy, {
                let history = inputs.read::<Vacancy>(&self.vacancies)?;
                for ordinal in 0..old_count {
                    let slot = history
                        .get(ordinal)?
                        .to_usize()
                        .ok_or_else(|| domain_error("invalid spring vacancy ordinal"))?;
                    if slot >= occupied || seen[slot] {
                        return Err(domain_error("invalid or repeated spring vacancy ordinal"));
                    }
                    seen[slot] = true;
                    if !flags[slot] && !structural.get(slot)? {
                        free_slots.push(slot);
                    }
                }
            });
        }
        // Raw mathematical flag edits are reconciled in increasing slot order.
        // Existing LIFO history is retained for every untouched vacant slot.
        for (slot, &active) in flags.iter().enumerate() {
            if active || structural.get(slot)? {
                occupied = occupied.max(slot + 1);
            }
        }
        if !initialized {
            for slot in (0..occupied).rev() {
                if !flags[slot] && !structural.get(slot)? {
                    free_slots.push(slot);
                }
            }
        } else {
            for slot in 0..occupied {
                if !flags[slot] && !structural.get(slot)? && !seen[slot] {
                    free_slots.push(slot);
                }
            }
        }
        let endpoint = |value: E| {
            value
                .to_usize()
                .filter(|&i| i < alive.logical_len())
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
        // Validate the original topology before breaking; cached subsets retain
        // the same proof without sorting unchanged/deleted endpoint slots again.
        cache.check(inputs.context(), edges, |edge| {
            if flags[edge] {
                Ok(Some([
                    endpoint(new_endpoints[edge * 2])?,
                    endpoint(new_endpoints[edge * 2 + 1])?,
                ]))
            } else {
                Ok(None)
            }
        })?;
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
            if rests[edge] < R::zero() {
                return Err(domain_error(
                    "active spring rest length must be nonnegative",
                ));
            }
            if let Some(breaking) = breaking
                && !structural.get(edge)?
            {
                let length = distance(a, b)?;
                if length <= R::epsilon() || length > breaking {
                    flags[edge] = false;
                    free_slots.push(edge);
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
        if let Some(radius) = radius {
            // Conservative hash-table admission: at most the fixed slot capacity,
            // <= next_power_of_two(2E) buckets (minimum four), one control byte
            // per bucket plus alignment/tail allowance. Membership never drives
            // traversal order, so hashing cannot change candidate or LIFO order.
            let buckets = edges
                .checked_mul(2)
                .and_then(|n| n.max(4).checked_next_power_of_two())
                .ok_or_else(|| domain_error("spring connection index capacity overflow"))?;
            let connection_bytes = buckets
                .checked_mul(std::mem::size_of::<[usize; 2]>() + 1)
                .and_then(|bytes| bytes.checked_add(64))
                .ok_or_else(|| domain_error("spring connection index byte size overflow"))?;
            let mut connection_work = inputs
                .context()
                .allocate_host(connection_bytes, || {
                    Ok(std::collections::HashSet::<[usize; 2]>::new())
                })
                .map_err(execution_error)?;
            let connections = inputs
                .context()
                .host_mut(&mut connection_work)
                .map_err(execution_error)?;
            connections.try_reserve(edges).map_err(|error| {
                domain_error(format!("cannot allocate spring connection index: {error}"))
            })?;
            for (edge, &active) in flags.iter().enumerate() {
                if active {
                    connections.insert([
                        endpoint(new_endpoints[edge * 2])?,
                        endpoint(new_endpoints[edge * 2 + 1])?,
                    ]);
                }
            }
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
                    if connections.contains(&[a, b]) {
                        return Ok(());
                    }
                    let free = if let Some(slot) = free_slots.pop() {
                        slot
                    } else if occupied < edges {
                        let slot = occupied;
                        occupied += 1;
                        slot
                    } else {
                        return Err(domain_error(
                            "spring healing exceeded the declared edge capacity",
                        ));
                    };
                    new_endpoints[free * 2] = first;
                    new_endpoints[free * 2 + 1] = second;
                    stiffnesses[free] = new_stiffness;
                    rests[free] = length * rest_scale;
                    rests[free].validate()?;
                    flags[free] = true;
                    windows[free] = false;
                    connections.insert([a, b]);
                    Ok(())
                },
            )?;
        }
        if let Some(result) = &self.next_endpoints {
            outputs.write(result, |out: &mut [E]| {
                out.copy_from_slice(new_endpoints);
                Ok(())
            })?;
        }
        if let Some(result) = &self.next_stiffness {
            outputs.write(result, |out: &mut [R]| {
                out.copy_from_slice(stiffnesses);
                Ok(())
            })?;
        }
        if let Some(result) = &self.next_rest_length {
            outputs.write(result, |out: &mut [R]| {
                out.copy_from_slice(rests);
                Ok(())
            })?;
        }
        outputs.write(&self.next_active, |out: &mut [bool]| {
            out.copy_from_slice(flags);
            Ok(())
        })?;
        if let Some(result) = &self.next_window {
            outputs.write(result, |out: &mut [bool]| {
                out.copy_from_slice(windows);
                Ok(())
            })?;
        }
        with_integer!(self.vacancy_kind, Vacancy, {
            outputs.write(&self.next_vacancies, |out: &mut [Vacancy]| {
                for (out, &slot) in out.iter_mut().zip(free_slots.iter()) {
                    *out = Vacancy::try_from(slot).map_err(|_| {
                        domain_error("spring vacancy ordinal exceeds its fixed representation")
                    })?;
                }
                Ok(())
            })?;
        });
        write_counter(
            outputs,
            &self.next_vacancy_count,
            self.count_kind,
            u64::try_from(free_slots.len())
                .map_err(|_| domain_error("spring vacancy count exceeds u64"))?,
        )?;
        write_counter(
            outputs,
            &self.next_occupied_slots,
            self.count_kind,
            u64::try_from(occupied)
                .map_err(|_| domain_error("spring occupied range exceeds u64"))?,
        )?;
        outputs.write(&self.next_initialized, |out: &mut [bool]| {
            out[0] = true;
            Ok(())
        })
    }
}

/// Addressing varies independently of real, Boolean and full-width endpoint ABIs.
struct RemodelReads<V, B, I> {
    position: V,
    alive: B,
    rigid: B,
    endpoints: I,
    stiffness: V,
    rest_length: V,
    active: B,
    structural: B,
    window: B,
}
