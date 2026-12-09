//! Exact integral Hamiltonian with independently bound integer state and parameters.
#[cfg(not(feature = "cpu"))]
use crate::native::HostWorkspace;
use crate::native::{
    domain_error, execution_error, integer_kind, read_integer_vector, write_integer_scalar,
};
use staged_math::{
    Result,
    execution::Update,
    kernel::{KernelInputs, KernelOutputs, KernelUpdate, PreparedKernel},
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
        kernel.with_implementation(move |binding|{
            let kinds=(integer_kind(binding.argument(&spins)?)?,integer_kind(binding.argument(&endpoints)?)?,integer_kind(binding.argument(&couplings)?)?,integer_kind(binding.argument(&fields)?)?,integer_kind(binding.argument(&result)?)?);
            let ports=(spins.clone(),endpoints.clone(),couplings.clone(),fields.clone(),result.clone());
            Ok(PreparedKernel::new(move |_|{let ports=ports.clone();Ok(move |inputs:&KernelInputs<'_>,outputs:&mut KernelOutputs<'_>|{
                let(spin_port,endpoint_port,coupling_port,field_port,result)=&ports;
                let spin_work=read_integer_vector(inputs,spin_port,kinds.0)?;let endpoint_work=read_integer_vector(inputs,endpoint_port,kinds.1)?;let coupling_work=read_integer_vector(inputs,coupling_port,kinds.2)?;let field_work=read_integer_vector(inputs,field_port,kinds.3)?;
                let spins=inputs.context().host(&spin_work).map_err(execution_error)?;let endpoints=inputs.context().host(&endpoint_work).map_err(execution_error)?;let couplings=inputs.context().host(&coupling_work).map_err(execution_error)?;let fields=inputs.context().host(&field_work).map_err(execution_error)?;
                for spin in spins{if *spin!=-1&&*spin!=1{return Err(domain_error("Ising spins must be exactly -1 or +1"));}}
                // Validate topology in a separate index, preserving the original
                // edge fold order for the exact Hamiltonian below.
                let bytes=couplings.len().checked_mul(std::mem::size_of::<[usize;2]>()).ok_or_else(||domain_error("Ising topology workspace exceeds native addressing"))?;
                let mut topology=inputs.context().allocate_host(bytes,||Ok(Vec::<[usize;2]>::with_capacity(couplings.len()))).map_err(execution_error)?;
                let topology=inputs.context().host_mut(&mut topology).map_err(execution_error)?;
                for pair in endpoints.as_chunks::<2>().0 {
                    let a=usize::try_from(pair[0]).map_err(|_|domain_error("Ising endpoint cannot address a native node"))?;
                    let b=usize::try_from(pair[1]).map_err(|_|domain_error("Ising endpoint cannot address a native node"))?;
                    if a>=b||b>=spins.len(){return Err(domain_error("Ising edges must be canonical non-self pairs within the node domain"));}
                    topology.push([a,b]);
                }
                topology.sort_unstable();
                if topology.windows(2).any(|pair|pair[0]==pair[1]) {return Err(domain_error("duplicate Ising interaction edge"));}
                let mut energy=0_i128;
                for(&spin,&field)in spins.iter().zip(fields){let term=spin.checked_mul(field).ok_or_else(||domain_error("Ising field term exceeds i128"))?;energy=energy.checked_sub(term).ok_or_else(||domain_error("Ising field energy exceeds i128"))?;}
                for(edge,&coupling)in couplings.iter().enumerate(){let a=usize::try_from(endpoints[edge*2]).map_err(|_|domain_error("Ising endpoint cannot address a native node"))?;let b=usize::try_from(endpoints[edge*2+1]).map_err(|_|domain_error("Ising endpoint cannot address a native node"))?;
                    if a>=b||b>=spins.len(){return Err(domain_error("Ising edges must be canonical non-self pairs within the node domain"));}
                    let term=coupling.checked_mul(spins[a]).and_then(|value|value.checked_mul(spins[b])).ok_or_else(||domain_error("Ising edge term exceeds i128"))?;
                    energy=energy.checked_sub(term).ok_or_else(||domain_error("Ising edge energy exceeds i128"))?;
                }
                write_integer_scalar(outputs,result,kinds.4,energy)
            })}))
        })
    }
}
