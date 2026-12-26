//! Model conventions and independently bindable physical roles.

use crate::{
    Axis, Error, FrictionRate, Impulse, Mass, Result, Stiffness, ThermalEnergy, TimeStep,
    compute::{Field, Inputs, Source},
    math::{Real, Vector},
};
use std::marker::PhantomData;

mod private {
    pub trait Sealed {}
}

/// Model-wide parameter types. Quantity roles remain distinct under either convention.
pub trait Convention: private::Sealed {
    /// Inertial mass.
    type Mass;
    /// Spring stiffness for both local and connecting springs.
    type Stiffness;
    /// Time increment for prescribed steps.
    type Step;
    /// Signed momentum jump for a single site.
    type Impulse;
    /// Velocity relaxation rate of a heat bath.
    type Rate;
    /// Bath energy k_B T.
    type ThermalEnergy;
    #[doc(hidden)]
    fn impulse(j: Self::Impulse) -> Impulse;
    #[doc(hidden)]
    fn rate(gamma: Self::Rate) -> FrictionRate;
    #[doc(hidden)]
    fn thermal(theta: Self::ThermalEnergy) -> ThermalEnergy;
    #[doc(hidden)]
    fn mass(m: Self::Mass) -> f64;
    #[doc(hidden)]
    fn stiffness(k: Self::Stiffness) -> f64;
    #[doc(hidden)]
    fn step(t: Self::Step) -> f64;
}

/// Use role-checked physical parameters without automatic unit conversion.
pub struct Dimensional;
/// Supply previously scaled binary64 parameters.
pub struct Dimensionless;
impl private::Sealed for Dimensional {}
impl private::Sealed for Dimensionless {}
impl Convention for Dimensional {
    type Mass = Mass;
    type Stiffness = Stiffness;
    type Step = TimeStep;
    type Impulse = Impulse;
    type Rate = FrictionRate;
    type ThermalEnergy = ThermalEnergy;
    fn impulse(j: Impulse) -> Impulse {
        j
    }
    fn rate(gamma: FrictionRate) -> FrictionRate {
        gamma
    }
    fn thermal(theta: ThermalEnergy) -> ThermalEnergy {
        theta
    }
    fn mass(m: Mass) -> f64 {
        m.0
    }
    fn stiffness(k: Stiffness) -> f64 {
        k.0
    }
    fn step(t: TimeStep) -> f64 {
        t.0
    }
}
impl Convention for Dimensionless {
    type Mass = f64;
    type Stiffness = f64;
    type Step = f64;
    type Impulse = f64;
    type Rate = f64;
    type ThermalEnergy = f64;
    fn impulse(j: f64) -> Impulse {
        Impulse(j)
    }
    fn rate(gamma: f64) -> FrictionRate {
        FrictionRate(gamma)
    }
    fn thermal(theta: f64) -> ThermalEnergy {
        ThermalEnergy(theta)
    }
    fn mass(m: f64) -> f64 {
        m
    }
    fn stiffness(k: f64) -> f64 {
        k
    }
    fn step(t: f64) -> f64 {
        t
    }
}

/// Select a convention once. It is checked statically and never consulted per site.
///
#[cfg_attr(
    feature = "chain",
    doc = r"
```compile_fail
use staged_physics::{Model,Dimensional,Mass,Stiffness};
let model=Model::resolve(staged_physics::compute::Precision::Double.prepare(|m|m),Dimensional).unwrap();
model.spring_chain(Stiffness(1.0), Mass(1.0)).unwrap();
```"
)]
pub struct Model<M: Convention>(pub(crate) crate::math::Slots<f64>, PhantomData<M>);
impl<M: Convention> Model<M> {
    /// Declare a physical or reduced model.
    pub fn resolve(manifest: crate::compute::Manifest, _: M) -> Result<Self> {
        let crate::compute::Specialization::Double(fields) = manifest.specialize() else {
            return Err(crate::Error::Kernel(
                "the legacy dimensional RK4 and particle laws require binary64",
            ));
        };
        Ok(Self(fields.into(), PhantomData))
    }
}

macro_rules! quantity {
    ($name:ident,$doc:literal) => {
        #[doc=$doc]
        pub struct $name<M: Convention>(pub(crate) Vector<Real>, PhantomData<M>);
        impl<M: Convention> $name<M> {
            /// Use the supplied site identity for correspondence across quantities.
            pub fn declare(_model: &Model<M>, axis: &Axis) -> Result<Self> {
                Ok(Self(_model.0.vector(axis)?, PhantomData))
            }
            /// Supply finite values in the selected convention. No rescaling occurs.
            pub fn bind(&self, inputs: &mut Inputs, source: impl Source<f64>) -> Result<()> {
                let data = source.into_values();
                if data.iter().any(|x| !x.is_finite()) {
                    return Err(Error::Kernel("non-finite physical input"));
                }
                self.0.bind(inputs, data)
            }
            /// Original handle for observations and plan inspection.
            pub fn field(&self) -> &Field<f64> {
                self.0.field()
            }
        }
    };
}
quantity!(
    Displacement,
    "Signed displacement from the equilibrium position of each site."
);
quantity!(Velocity, "Rate of change of each site's displacement.");
