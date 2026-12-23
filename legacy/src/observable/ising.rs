//! Exact integral Hamiltonian with independently bound integer state and parameters.
#[cfg(not(feature = "cpu"))]
use crate::native::HostWorkspace;
use crate::native::{
    IntegerKind, domain_error, execution_error, integer_kind, read_integer_vector,
    refresh_integer_vector, write_integer_scalar,
};
use staged_math::{
    Result,
    execution::Update,
    kernel::{
        HostAllocation, KernelInputs, KernelOutputs, KernelPort, KernelUpdate, PreparedKernel,
    },
    scalar::Scalar,
    tensor::Tensor,
};
/// Exact H = -sum_edges J s_i s_j - sum_i h_i s_i, with spins exactly -1 or +1.
/// Every input and result keeps its own Integer ABI. Checked i128 working arithmetic
/// errors on overflow or a value outside its range, without a floating intermediary.
/// Analytic and decision-equivalent fields retain their distinct meanings.
pub struct IsingEnergy<'state> {
    spins: &'state Tensor,
    endpoint_ordinals: &'state Tensor,
    couplings: &'state Tensor,
    fields: &'state Tensor,
}
/// Exact read-only energy uses the algorithm's admitted signed working range.
/// The resulting ABI is chosen once during measurement preparation; no state is cast.
impl TryFrom<IsingEnergy<'_>>
    for staged_math::execution::ObservationDefinition<staged_math::scalar::ScalarObservation>
{
    type Error = staged_math::Error;
    fn try_from(observable: IsingEnergy<'_>) -> Result<Self> {
        let mut result = Scalar::declare()?.with_integer_bounds(
            staged_math::scalar::IntegerBounds::inclusive(i128::MIN..=i128::MAX)?,
        )?;
        result.with_initializer(staged_math::integer!(0))?;
        Self::declare(observable.write_result_to(&mut result)?, &result)
    }
}
impl<'state> IsingEnergy<'state> {
    /// Declares the Hamiltonian independently of dynamics and destination ownership.
    pub fn declare(
        spins: &'state Tensor,
        endpoint_ordinals: &'state Tensor,
        couplings: &'state Tensor,
        fields: &'state Tensor,
    ) -> Self {
        Self {
            spins,
            endpoint_ordinals,
            couplings,
            fields,
        }
    }
    /// Describes exact energy. Endpoints are explicit zero-based native ordinals.
    /// Edge lists are canonical non-self pairs, with each interaction counted once.
    /// Inputs and destination require ordinary math lifetime bounds or explicit ABIs.
    ///
    /// Returns a deferred effect. Numerical state changes only when the composed run executes.
    pub fn write_result_to(self, destination: &mut Scalar) -> Result<Update> {
        let Self {
            spins,
            endpoint_ordinals,
            couplings,
            fields,
        } = self;
        if spins.axes() != fields.axes()
            || endpoint_ordinals.axes().len() != 2
            || endpoint_ordinals.axes()[1].len() != 2
            || couplings.axes() != &endpoint_ordinals.axes()[..1]
        {
            return Err(domain_error(
                "Ising state, fields and edge axes are incompatible",
            ));
        }
        let mut kernel = KernelUpdate::declare("exact integral Ising energy")?;
        let spins = kernel.read(spins);
        let endpoints = kernel.read(endpoint_ordinals);
        let couplings = kernel.read(couplings);
        let fields = kernel.read(fields);
        let result = kernel.write_result_to(destination);
        kernel.with_implementation(move |binding| {
            let ports = [
                spins.clone(),
                endpoints.clone(),
                couplings.clone(),
                fields.clone(),
                result.clone(),
            ];
            let kinds = ports
                .iter()
                .map(|port| integer_kind(binding.argument(port)?))
                .collect::<Result<Vec<_>>>()?;
            Ok(PreparedKernel::new(move |inputs| {
                let ports = ports.clone();
                let kinds = kinds.clone();
                let mut workspace = IsingWorkspace::new(inputs, &ports, &kinds)?;
                Ok(
                    move |inputs: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                        let energy = workspace.energy(inputs, &ports, &kinds)?;
                        write_integer_scalar(outputs, &ports[4], kinds[4], energy)
                    },
                )
            }))
        })
    }
}

/// Derived, admitted workspace private to one run. It is rebuilt on restoration;
/// authoritative spins, parameters and topology remain declared mathematical inputs.
struct IsingWorkspace {
    spins: HostAllocation<Vec<i128>>,
    endpoints: HostAllocation<Vec<i128>>,
    couplings: HostAllocation<Vec<i128>>,
    fields: HostAllocation<Vec<i128>>,
    topology: HostAllocation<Vec<[usize; 2]>>,
    topology_valid: bool,
}

impl IsingWorkspace {
    /// Allocates conversion/topology arrays once, after numerical admission.
    fn new(
        inputs: &KernelInputs<'_>,
        ports: &[KernelPort; 5],
        kinds: &[IntegerKind],
    ) -> Result<Self> {
        let spins = read_integer_vector(inputs, &ports[0], kinds[0])?;
        let endpoints = read_integer_vector(inputs, &ports[1], kinds[1])?;
        let couplings = read_integer_vector(inputs, &ports[2], kinds[2])?;
        let fields = read_integer_vector(inputs, &ports[3], kinds[3])?;
        let edges = inputs
            .context()
            .host(&couplings)
            .map_err(execution_error)?
            .len();
        let bytes = edges
            .checked_mul(std::mem::size_of::<[usize; 2]>())
            .ok_or_else(|| domain_error("Ising topology workspace exceeds native addressing"))?;
        let topology = inputs
            .context()
            .allocate_host(bytes, || Ok(Vec::with_capacity(edges)))
            .map_err(execution_error)?;
        Ok(Self {
            spins,
            endpoints,
            couplings,
            fields,
            topology,
            topology_valid: false,
        })
    }

    /// Refreshes values in their original fold order. Only actual endpoint edits
    /// invalidate the sorted uniqueness index; failed refreshes cannot certify it.
    fn energy(
        &mut self,
        inputs: &KernelInputs<'_>,
        ports: &[KernelPort; 5],
        kinds: &[IntegerKind],
    ) -> Result<i128> {
        refresh_integer_vector(inputs, &ports[0], kinds[0], &mut self.spins)?;
        match refresh_integer_vector(inputs, &ports[1], kinds[1], &mut self.endpoints) {
            Ok(changed) => self.topology_valid &= !changed,
            Err(error) => {
                self.topology_valid = false;
                return Err(error);
            }
        }
        refresh_integer_vector(inputs, &ports[2], kinds[2], &mut self.couplings)?;
        refresh_integer_vector(inputs, &ports[3], kinds[3], &mut self.fields)?;
        let context = inputs.context();
        let spins = context.host(&self.spins).map_err(execution_error)?;
        let endpoints = context.host(&self.endpoints).map_err(execution_error)?;
        let couplings = context.host(&self.couplings).map_err(execution_error)?;
        let fields = context.host(&self.fields).map_err(execution_error)?;
        for spin in spins {
            if *spin != -1 && *spin != 1 {
                return Err(domain_error("Ising spins must be exactly -1 or +1"));
            }
        }
        if !self.topology_valid {
            let topology = context
                .host_mut(&mut self.topology)
                .map_err(execution_error)?;
            topology.clear();
            for pair in endpoints.as_chunks::<2>().0 {
                let first = usize::try_from(pair[0])
                    .map_err(|_| domain_error("Ising endpoint cannot address a native node"))?;
                let second = usize::try_from(pair[1])
                    .map_err(|_| domain_error("Ising endpoint cannot address a native node"))?;
                if first >= second || second >= spins.len() {
                    return Err(domain_error(
                        "Ising edges must be canonical non-self pairs within the node domain",
                    ));
                }
                topology.push([first, second]);
            }
            topology.sort_unstable();
            if topology.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(domain_error("duplicate Ising interaction edge"));
            }
            self.topology_valid = true;
        }
        let mut energy = 0_i128;
        for (&spin, &field) in spins.iter().zip(fields) {
            let term = spin
                .checked_mul(field)
                .ok_or_else(|| domain_error("Ising field term exceeds i128"))?;
            energy = energy
                .checked_sub(term)
                .ok_or_else(|| domain_error("Ising field energy exceeds i128"))?;
        }
        for (edge, &coupling) in couplings.iter().enumerate() {
            // The index is validated above or retained from the exact unchanged endpoints.
            let first = endpoints[edge * 2] as usize;
            let second = endpoints[edge * 2 + 1] as usize;
            let term = coupling
                .checked_mul(spins[first])
                .and_then(|value| value.checked_mul(spins[second]))
                .ok_or_else(|| domain_error("Ising edge term exceeds i128"))?;
            energy = energy
                .checked_sub(term)
                .ok_or_else(|| domain_error("Ising edge energy exceeds i128"))?;
        }
        Ok(energy)
    }
}
