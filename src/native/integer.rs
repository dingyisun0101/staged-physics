//! Exact independent integer representations, with no floating intermediary.
use super::domain_error;
#[cfg(all(not(feature = "cpu"), any(feature = "networks", feature = "particles")))]
use crate::native::HostWorkspace;
use num_traits::{FromPrimitive, ToPrimitive};
use staged_math::{
    Result,
    kernel::{KernelArgument, KernelInputs, KernelOutputs, KernelPort},
};

/// Fixed integer ABI selected during preparation.
#[derive(Clone, Copy)]
pub(crate) enum IntegerKind {
    I8,
    I16,
    I32,
    I64,
    I128,
    Isize,
    U8,
    U16,
    U32,
    U64,
    U128,
    Usize,
}
/// Dispatches a native integer implementation once at an operation boundary.
macro_rules! with_integer {
    ($kind:expr, $native:ident, $body:block) => {
        match $kind {
            $crate::native::IntegerKind::I8 => {
                type $native = i8;
                $body
            }
            $crate::native::IntegerKind::I16 => {
                type $native = i16;
                $body
            }
            $crate::native::IntegerKind::I32 => {
                type $native = i32;
                $body
            }
            $crate::native::IntegerKind::I64 => {
                type $native = i64;
                $body
            }
            $crate::native::IntegerKind::I128 => {
                type $native = i128;
                $body
            }
            $crate::native::IntegerKind::Isize => {
                type $native = isize;
                $body
            }
            $crate::native::IntegerKind::U8 => {
                type $native = u8;
                $body
            }
            $crate::native::IntegerKind::U16 => {
                type $native = u16;
                $body
            }
            $crate::native::IntegerKind::U32 => {
                type $native = u32;
                $body
            }
            $crate::native::IntegerKind::U64 => {
                type $native = u64;
                $body
            }
            $crate::native::IntegerKind::U128 => {
                type $native = u128;
                $body
            }
            $crate::native::IntegerKind::Usize => {
                type $native = usize;
                $body
            }
        }
    };
}
#[cfg(any(feature = "particles", feature = "categorical"))]
pub(crate) use with_integer;
/// Rejects noninteger arguments instead of reinterpreting or casting them.
pub(crate) fn integer_kind(argument: &KernelArgument) -> Result<IntegerKind> {
    macro_rules! candidate { ($($native:ty => $kind:ident),*) => {$(if argument.has_representation::<$native>() {return Ok(IntegerKind::$kind);})*}; }
    candidate!(i8=>I8,i16=>I16,i32=>I32,i64=>I64,i128=>I128,isize=>Isize,u8=>U8,u16=>U16,u32=>U32,u64=>U64,u128=>U128,usize=>Usize);
    Err(domain_error(
        "physical index/counter/count requires an Integer representation",
    ))
}
/// Reads an indexed RNG coordinate, rejecting negative values and values above u64.
pub(crate) fn read_counter(
    inputs: &KernelInputs<'_>,
    port: &KernelPort,
    kind: IntegerKind,
) -> Result<u64> {
    with_integer!(kind, Native, {
        inputs
            .read::<Native>(port)?
            .get(0)?
            .to_u64()
            .ok_or_else(|| domain_error("physical counter must be in 0..=u64::MAX"))
    })
}
/// Writes an exact next counter in its original ABI; overflow is an error.
pub(crate) fn write_counter(
    outputs: &mut KernelOutputs<'_>,
    port: &KernelPort,
    kind: IntegerKind,
    value: u64,
) -> Result<()> {
    with_integer!(kind, Native, {
        let value = Native::from_u64(value)
            .ok_or_else(|| domain_error("physical counter exceeds its fixed representation"))?;
        outputs.write(port, |result: &mut [Native]| {
            result[0] = value;
            Ok(())
        })
    })
}

/// Admitted exact signed working values for integral physical algorithms. The
/// authoritative owner's ABI is unchanged; values outside i128 error explicitly.
#[cfg(feature = "networks")]
pub(crate) fn read_integer_vector(
    inputs: &KernelInputs<'_>,
    port: &KernelPort,
    kind: IntegerKind,
) -> Result<staged_math::kernel::HostAllocation<Vec<i128>>> {
    with_integer!(kind, Native, {
        let values = inputs.read::<Native>(port)?;
        let bytes = values
            .len()
            .checked_mul(std::mem::size_of::<i128>())
            .ok_or_else(|| domain_error("integral physical workspace overflow"))?;
        let mut working = inputs
            .context()
            .allocate_host(bytes, || Ok(vec![0_i128; values.len()]))
            .map_err(super::execution_error)?;
        let output = inputs
            .context()
            .host_mut(&mut working)
            .map_err(super::execution_error)?;
        for (out, value) in output.iter_mut().zip(values.iter()) {
            *out=value.to_i128().ok_or_else(||domain_error("integral physical algorithm requires values within the checked i128 working range"))?;
        }
        Ok(working)
    })
}

/// Refreshes an admitted per-run working array without allocating. Reports
/// whether any exact value changed, so topology validation can be cached safely.
#[cfg(feature = "networks")]
pub(crate) fn refresh_integer_vector(
    inputs: &KernelInputs<'_>,
    port: &KernelPort,
    kind: IntegerKind,
    working: &mut staged_math::kernel::HostAllocation<Vec<i128>>,
) -> Result<bool> {
    with_integer!(kind, Native, {
        let values = inputs.read::<Native>(port)?;
        let output = inputs
            .context()
            .host_mut(working)
            .map_err(super::execution_error)?;
        if output.len() != values.len() {
            return Err(domain_error(
                "integral physical workspace cardinality changed",
            ));
        }
        let mut changed = false;
        for (destination, source) in output.iter_mut().zip(values.iter()) {
            let value = source.to_i128().ok_or_else(|| domain_error(
                "integral physical algorithm requires values within the checked i128 working range",
            ))?;
            changed |= *destination != value;
            *destination = value;
        }
        Ok(changed)
    })
}
/// Publishes an exact integral result directly into the destination's chosen ABI.
#[cfg(feature = "networks")]
pub(crate) fn write_integer_scalar(
    outputs: &mut KernelOutputs<'_>,
    port: &KernelPort,
    kind: IntegerKind,
    value: i128,
) -> Result<()> {
    with_integer!(kind, Native, {
        let value = Native::from_i128(value).ok_or_else(|| {
            domain_error("integral physical result exceeds the destination representation")
        })?;
        outputs.write(port, |result: &mut [Native]| {
            result[0] = value;
            Ok(())
        })
    })
}
