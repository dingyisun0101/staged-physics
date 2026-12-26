//! Deferred physical roles. A collection borrows declarations only while
//! building the program. It never owns another copy of a run's state.

use crate::{
    Axis, Convention, Error, ForceSum, Model, ParticleError, ParticleForces, Particles, Result,
    compute::{Field, Inputs, Measurement, Source},
    math::{Matrix, Real, Tensor, Vector, sum_tree},
};
use std::marker::PhantomData;

macro_rules! coordinates {
    ($name:ident, $doc:literal) => {
        #[doc=$doc]
        pub struct $name<M: Convention>(pub(super) Matrix<Real>, PhantomData<M>);

        impl<M: Convention> $name<M> {
            /// Rows are logical particles and columns are spatial components.
            pub fn declare(model: &Model<M>, particles: &Axis, components: &Axis) -> Result<Self> {
                if particles == components {
                    return Err(Error::Kernel(
                        "particle and component axes must be distinct",
                    ));
                }
                Ok(Self(model.0.matrix(particles, components)?, PhantomData))
            }

            /// Supply finite binary64 components with the component axis varying fastest.
            pub fn bind(&self, inputs: &mut Inputs, data: impl Source<f64>) -> Result<()> {
                self.0.bind(inputs, data)
            }

            /// Read or align the original mathematical declaration.
            pub fn tensor(&self) -> &Tensor<Real> {
                self.0.tensor()
            }

            /// Original compute identity for observation and checkpointing.
            pub fn field(&self) -> &Field<f64> {
                self.0.field()
            }
        }
    };
}

coordinates!(
    Positions,
    "Unwrapped particle coordinates in the model's length convention."
);
coordinates!(
    Velocities,
    "Particle velocities in the same component order as positions."
);

/// One independent, positive inertial mass per logical particle.
pub struct Masses<M: Convention> {
    values: Vector<Real>,
    mode: PhantomData<M>,
    // A reduction must match this capability and the ordered input fields.
    pub(super) kinetic: crate::compute::ReductionKey<f64>,
}

impl<M: Convention> Masses<M> {
    /// Share the particle axis with the motion fields.
    pub fn declare(model: &Model<M>, particles: &Axis) -> Result<Self> {
        Ok(Self {
            values: model.0.vector(particles)?,
            mode: PhantomData,
            kinetic: Default::default(),
        })
    }

    /// Supply masses in the model's chosen convention. The physical mode
    /// requires [crate::Mass] and the dimensionless mode accepts f64.
    ///
    /// ```compile_fail
    /// use staged_physics::{Axis,Dimensional,Masses,Model,compute::Inputs};
    /// let model = Model::resolve(staged_physics::compute::Precision::Double.prepare(|m|m),Dimensional).unwrap();
    /// let m = Masses::declare(&model,&Axis::with_length(1).unwrap()).unwrap();
    /// m.bind(&mut Inputs::new(),[1.0_f64]).unwrap();
    /// ```
    pub fn bind(
        &self,
        inputs: &mut Inputs,
        values: impl IntoIterator<Item = M::Mass>,
    ) -> Result<()> {
        let n = self.values.axis().length();
        let mut data = Vec::new();
        data.try_reserve_exact(n)
            .map_err(|_| Error::AllocationFailed)?;
        for value in values {
            if data.len() == n {
                return Err(Error::LengthMismatch);
            }
            let mass = M::mass(value);
            if !mass.is_finite() || mass <= 0.0 {
                return Err(Error::Kernel("expected a finite positive mass"));
            }
            data.push(mass);
        }
        self.values.bind(inputs, data)
    }

    /// The original mathematical declaration.
    pub fn tensor(&self) -> &Tensor<Real> {
        self.values.tensor()
    }

    /// Read-only binding and checkpoint identity.
    pub fn field(&self) -> &Field<f64> {
        self.values.field()
    }
}

/// Current physical time. Keep it in the same checkpoint as the particle state.
pub struct SimulationTime<M: Convention>(pub(super) Field<f64>, PhantomData<M>);

impl<M: Convention> SimulationTime<M> {
    /// Declare a scalar in the model's time convention.
    pub fn declare(model: &Model<M>) -> Result<Self> {
        Ok(Self(model.0.manifest().field(model.0, [])?, PhantomData))
    }

    /// Supply the finite time of the initial boundary.
    pub fn bind(&self, inputs: &mut Inputs, time: f64) -> Result<()> {
        if !time.is_finite() {
            return Err(Error::Kernel("non-finite simulation time"));
        }
        inputs.bind_shaped(&self.0, [], [time])
    }

    /// Original time identity for observation and checkpointing.
    pub fn field(&self) -> &Field<f64> {
        &self.0
    }
}

/// Aligned physical declarations for a D-component particle law. Borrowing
/// mutable coordinates authorizes motion declarations, never writes to mass.
///
/// ```compile_fail
/// use staged_physics::{Axis, Dimensionless, Masses, Model, ParticleFields, Positions, Velocities};
/// let model = Model::resolve(staged_physics::compute::Precision::Double.prepare(|m|m),Dimensionless).unwrap();
/// let n = Axis::with_length(4).unwrap();
/// let d = Axis::with_length(2).unwrap();
/// let mut x = Positions::declare(&model,&n,&d).unwrap();
/// let mut v = Velocities::declare(&model,&n,&d).unwrap();
/// let m = Masses::declare(&model,&n).unwrap();
/// ParticleFields::<_,2>::new(&mut v, &mut x, &m).unwrap();
/// ```
///
/// ```compile_fail
/// use staged_physics::{Axis, Dimensional, Dimensionless, Masses, Model, ParticleFields, Positions, Velocities};
/// let model = Model::resolve(staged_physics::compute::Precision::Double.prepare(|m|m),Dimensionless).unwrap();
/// let n = Axis::with_length(4).unwrap();
/// let d = Axis::with_length(2).unwrap();
/// let mut x = Positions::declare(&model,&n,&d).unwrap();
/// let mut v = Velocities::declare(&model,&n,&d).unwrap();
/// let m = Masses::declare(&Model::resolve(staged_physics::compute::Precision::Double.prepare(|m|m),Dimensional).unwrap(),&n).unwrap();
/// ParticleFields::<_,2>::new(&mut x, &mut v, &m).unwrap();
/// ```
pub struct ParticleFields<'a, M: Convention, const D: usize> {
    pub(super) x: &'a mut Positions<M>,
    pub(super) v: &'a mut Velocities<M>,
    pub(super) m: &'a Masses<M>,
}

impl<'a, M: Convention, const D: usize> ParticleFields<'a, M, D> {
    /// Check ordered identity once, before a force law or workspace is built.
    pub fn new(
        x: &'a mut Positions<M>,
        v: &'a mut Velocities<M>,
        m: &'a Masses<M>,
    ) -> Result<Self> {
        x.tensor().check_alignment(v.tensor())?;
        let axes = x.tensor().axes();
        if &axes[0] != m.values.axis() {
            return Err(Error::Kernel("unrelated particle axis"));
        }
        if axes[1].length() != D {
            return Err(Error::ShapeMismatch);
        }
        Ok(Self { x, v, m })
    }

    /// Logical particle count shared by all three roles.
    pub fn count(&self) -> usize {
        self.m.values.axis().length()
    }

    /// Sum the kinetic energy in particle order with the fixed math tree.
    /// Only velocities and masses are dependencies.
    pub fn kinetic_energy(&self) -> Measurement<f64> {
        self.v
            .kinetic_energy(self.m)
            .expect("particle axes already checked")
    }

    /// Observe the force at the current state and time. The observation owns
    /// its row-major result. It never advances motion or the clock.
    pub fn forces(
        &self,
        time: &SimulationTime<M>,
        law: impl Fn(&mut ForceSum<'_, D>) -> std::result::Result<(), ParticleError>
        + Send
        + Sync
        + 'static,
    ) -> Result<Measurement<Vec<f64>>> {
        let n = self.count();
        self.x.field().manifest().array(
            "particle forces",
            (self.x.field(), self.v.field(), self.m.field(), time.field()),
            n * D,
            move |(x, v, m, t), out| {
                let state = Particles::bound(x, v, m).map_err(kernel_error)?;
                let mut work = ParticleForces::new(n).map_err(kernel_error)?;
                let forces = work.evaluate(state, t[0], &law).map_err(kernel_error)?;
                for (dest, f) in out.iter_mut().zip(forces.as_flattened()) {
                    *dest = f.0;
                }
                Ok(())
            },
        )
    }
}

impl<M: Convention> Velocities<M> {
    /// Declare the same kinetic energy without a position field or collection.
    pub fn kinetic_energy(&self, masses: &Masses<M>) -> Result<Measurement<f64>> {
        let axes = self.tensor().axes();
        if &axes[0] != masses.values.axis() {
            return Err(Error::Kernel("unrelated particle axis"));
        }
        let d = axes[1].length();
        Ok(self
            .field()
            .manifest()
            .measure(
                "particle kinetic energy",
                (self.field(), masses.field()),
                move |(v, m)| {
                    let energy = sum_tree(m.len(), |i| {
                        if m[i] <= 0.0 {
                            return f64::NAN;
                        }
                        let mut speed2 = 0.0;
                        for &u in &v[i * d..(i + 1) * d] {
                            speed2 += u * u;
                        }
                        0.5 * m[i] * speed2
                    });
                    if !energy.is_finite() {
                        return Err(Error::Kernel("invalid particle kinetic energy"));
                    }
                    Ok(energy)
                },
            )
            .with_device_reduction(&masses.kinetic))
    }
}

pub(super) fn kernel_error(e: ParticleError) -> Error {
    match e {
        ParticleError::Shape => Error::ShapeMismatch,
        ParticleError::AllocationFailed => Error::AllocationFailed,
        ParticleError::Mass(_) => Error::Kernel("invalid particle mass"),
        ParticleError::Motion(_) => Error::Kernel("non-finite particle motion"),
        ParticleError::Force(_) => Error::Kernel("non-finite particle force"),
        ParticleError::Time => Error::Kernel("unresolvable physical step"),
        ParticleError::Search(_) => Error::Kernel("invalid geometric search"),
        ParticleError::Connection(_) => Error::Kernel("invalid connection geometry"),
        ParticleError::Law(reason) => Error::Kernel(reason),
    }
}
