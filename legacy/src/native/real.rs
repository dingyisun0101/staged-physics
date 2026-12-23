//! Native precision dispatch occurs outside numerical loops.
#[cfg(all(not(feature = "cpu"), feature = "particles"))]
use crate::native::HostWorkspace;
use num_traits::{Float, FromPrimitive};
use staged_math::{
    Error, ErrorKind, Result,
    domain::Real as RealDomain,
    execution::Update,
    kernel::{
        KernelBinding, KernelInputs, KernelOutputs, KernelPort, KernelUpdate, PreparedKernel,
    },
    scalar::Representation,
};

/// Optional declared bounds retain the model's spatial partition and pair order.
#[cfg(feature = "particles")]
pub(crate) type SearchBounds<'value, 'borrow, R> = Option<(
    &'borrow staged_math::kernel::KernelValues<'value, R>,
    &'borrow staged_math::kernel::KernelValues<'value, R>,
)>;

/// Only real scientific components implement this internal numerical capability.
pub(crate) trait Real: Representation<Domain = RealDomain> + Float + FromPrimitive {
    /// Uses the selected precision's own indexed Gaussian mapping.
    #[cfg(all(feature = "stochastic", feature = "particles"))]
    fn normal(
        random: staged_math::algorithm::random::IndexedRng,
        step: u64,
        domain: u64,
        particle: u64,
        component: u64,
    ) -> Self;
    /// Rebuilds mathematical spatial cells from this call's current positions.
    #[cfg(feature = "particles")]
    fn visit_candidates(
        inputs: &KernelInputs<'_>,
        positions: &[Self],
        dimension: usize,
        radius: Self,
        bounds: SearchBounds<'_, '_, Self>,
        visit: impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<()>;
}
macro_rules! real {
    ($($native:ty),*) => {$(impl Real for $native {
        #[cfg(all(feature="stochastic",feature="particles"))]
        #[inline]
        fn normal(random: staged_math::algorithm::random::IndexedRng, step:u64, domain:u64, particle:u64, component:u64)->Self { random.standard_normal_as::<Self>(step,domain,particle,component) }
        #[cfg(feature="particles")]
        fn visit_candidates(inputs:&KernelInputs<'_>, positions:&[Self], dimension:usize, radius:Self, bounds:SearchBounds<'_,'_,Self>, visit:impl FnMut(usize,usize)->Result<()>)->Result<()> { spatial_candidates(inputs,positions,dimension,radius,bounds,visit) }
    })*};
}
real!(f32, f64);

/// Conservative payload reservation covers native occupied-cell/hash storage and
/// the provider's bounded neighboring-cell stencil before any cache construction.
/// Empty inputs use a unit box; nonempty bounds enclose all current positions.
#[cfg(feature = "particles")]
fn spatial_candidates<R: Real + staged_math::structure::SpatialReal>(
    inputs: &KernelInputs<'_>,
    positions: &[R],
    dimension: usize,
    radius: R,
    bounds: SearchBounds<'_, '_, R>,
    mut visit: impl FnMut(usize, usize) -> Result<()>,
) -> Result<()> {
    use crate::native::{domain_error, execution_error};
    let count = positions.len() / dimension;
    let offsets = 3_usize
        .checked_pow(u32::try_from(dimension).unwrap_or(u32::MAX))
        .filter(|&n| n <= 65_536)
        .unwrap_or(0);
    let bytes = count
        .checked_mul(384)
        .and_then(|n| n.checked_add(dimension.checked_mul(256)?))
        .and_then(|n| {
            n.checked_add(
                offsets.checked_mul(
                    dimension
                        .checked_mul(2 * std::mem::size_of::<isize>())?
                        .checked_add(64)?,
                )?,
            )
        })
        .ok_or_else(|| domain_error("spatial-cache reservation overflow"))?;
    let cache = inputs
        .context()
        .allocate_host(bytes, || {
            Ok((|| -> Result<_> {
                let mut minimum = vec![R::zero(); dimension];
                let mut maximum = vec![R::one(); dimension];
                if let Some((lower, upper)) = bounds {
                    for component in 0..dimension {
                        minimum[component] = lower.get(component)?;
                        maximum[component] = upper.get(component)?;
                    }
                } else if count > 0 {
                    for component in 0..dimension {
                        let mut lo = positions[component];
                        let mut hi = lo;
                        for p in positions.chunks_exact(dimension) {
                            lo = lo.min(p[component]);
                            hi = hi.max(p[component]);
                        }
                        minimum[component] = lo - radius;
                        maximum[component] = hi + radius;
                    }
                }
                let mut cells =
                    staged_math::structure::NativeSpatialIndex::new(&minimum, &maximum, radius)
                        .map_err(|error| domain_error(error.to_string()))?;
                cells
                    .rebuild(positions, count)
                    .map_err(|error| domain_error(error.to_string()))?;
                Ok(cells)
            })())
        })
        .map_err(execution_error)?;
    let cells = inputs
        .context()
        .host(&cache)
        .map_err(execution_error)?
        .as_ref()
        .map_err(|error| domain_error(error.to_string()))?;
    let mut failure = None;
    cells.for_each_candidate_pair(|first, second| {
        if failure.is_none() {
            failure = visit(first, second).err();
        }
    });
    if let Some(error) = failure {
        return Err(error);
    }
    Ok(())
}

/// A statically specialized complete physical operation, without hidden state.
pub(crate) trait RealOperation: Clone + Send + Sync + 'static {
    /// Fixes non-real argument representations once; filling is forbidden here.
    fn bind(&mut self, _binding: &KernelBinding) -> Result<()> {
        Ok(())
    }
    /// Uses the ordinary per-run factory; derived caches may specialize this method.
    fn prepare<R: Real>(self) -> PreparedKernel {
        prepare::<R, Self>(self)
    }
    /// Evaluates one effect boundary into private, checked mathematical results.
    fn apply<R: Real>(
        &self,
        inputs: &KernelInputs<'_>,
        outputs: &mut KernelOutputs<'_>,
    ) -> Result<()>;
}

/// Selects one concrete real implementation after joint binding, never per element.
pub(crate) fn lower_real<O: RealOperation>(
    kernel: KernelUpdate,
    anchor: KernelPort,
    operation: O,
) -> Result<Update> {
    kernel.with_implementation(move |binding| {
        let mut operation = operation.clone();
        operation.bind(binding)?;
        let argument = binding.argument(&anchor)?;
        if argument.has_representation::<f32>() { Ok(operation.prepare::<f32>()) }
        else if argument.has_representation::<f64>() { Ok(operation.prepare::<f64>()) }
        else { Err(Error::new(ErrorKind::Representation, "this physical operation requires Real f32 or f64; explicitly convert other domains")) }
    })
}
/// Each independent launch owns its operation; only declared objects carry state.
fn prepare<R: Real, O: RealOperation>(operation: O) -> PreparedKernel {
    PreparedKernel::new(move |_| {
        let operation = operation.clone();
        Ok(
            move |inputs: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                operation.apply::<R>(inputs, outputs)
            },
        )
    })
}
