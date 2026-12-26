#![allow(dead_code)]
use staged_physics::compute::*;
pub fn manifest() -> Manifest {
    ExecutionContext::declare().manifest()
}
pub fn double() -> Binding<f64> {
    let Specialization::Double(binding) = manifest().specialize() else {
        unreachable!()
    };
    binding
}
pub fn single() -> Binding<f32> {
    let Specialization::Single(binding) = Precision::Single.prepare(|m| m.specialize()) else {
        unreachable!()
    };
    binding
}
