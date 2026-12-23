//! Model conventions and independently bindable physical roles.

use crate::{
    Axis, Error, Result,
    compute::{Field, Inputs, Source},
    math::{Real, Vector},
};
use std::marker::PhantomData;

/// A mass magnitude in the model's consistent system of units.
#[derive(Clone, Copy, Debug)]
pub struct Mass(pub f64);
/// A spring stiffness in mass per time squared.
#[derive(Clone, Copy, Debug)]
pub struct Stiffness(pub f64);
/// A physical time increment.
#[derive(Clone, Copy, Debug)]
pub struct TimeStep(pub f64);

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
/// ```compile_fail
/// use staged_physics::{Model,Dimensional,Mass,Stiffness};
/// let model=Model::declare(Dimensional);
/// model.spring_chain(Stiffness(1.0), Mass(1.0)).unwrap();
/// ```
pub struct Model<M: Convention>(PhantomData<M>);
impl<M: Convention> Model<M> {
    /// Declare a physical or reduced model.
    pub fn declare(_: M) -> Self {
        Self(PhantomData)
    }
}

macro_rules! quantity {
    ($name:ident,$doc:literal) => {
        #[doc=$doc]
        pub struct $name<M: Convention>(pub(crate) Vector<Real>, PhantomData<M>);
        impl<M: Convention> $name<M> {
            /// Use the supplied site identity for correspondence across quantities.
            pub fn declare(_model: &Model<M>, axis: &Axis) -> Result<Self> {
                Ok(Self(Vector::declare(axis)?, PhantomData))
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
