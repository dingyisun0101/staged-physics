//! Standalone laws, connection geometry and typed chain and particle state.
//! Spring, impulse, bath, image and connection rules need no execution context.

#[cfg(feature = "state")]
mod mechanics;
#[cfg(feature = "state")]
pub use mechanics::{ForcePerLength, Motion, OutwardForce, PairValue, PeriodicCell, SpringMass};
mod baoab;
#[cfg(feature = "discrete")]
pub mod discrete;
pub use baoab::{Baoab, BaoabError, BaoabStep};
#[cfg(feature = "chain")]
mod chain_rk4;
mod radial_sum;
pub mod splitting;
pub use radial_sum::{RadialTotals, radial_sum};

mod boundary;
pub use boundary::{
    ConnectionBoundary, ConnectionChanges, ConnectionOrder, OrderedConnections, PairedConnection,
};
mod capacity;
pub use capacity::{CapacityError, ConnectionCapacity};
mod connection;
pub use connection::{Connection, ConnectionError, ConnectionId, ConnectionImage};

mod connection_impulses;
pub use connection_impulses::{
    ConnectionEvent, ConnectionImpulseError, ConnectionImpulses, PairImpulse,
};

mod selection;
pub use math::MatchingRule as FormationRule;
pub use selection::{FormationCandidate, FormationSelector, SelectionError};

mod trials;
pub use trials::{
    ConnectionDraws, ConnectionEvents, ConnectionPairingKey, ConnectionProbability,
    ConnectionStream, InvalidProbability,
};

mod particles;
pub use particles::{MassValues, ParticleError, Particles};
mod particle_forces;
pub use particle_forces::{ForceSum, PairForce, ParticleForces};
mod radial;
pub use radial::RadialInteraction;
mod particle_rk4;
pub use particle_rk4::{ParticleMotion, ParticleRk4};

mod parameters;
pub use parameters::{Force, FrictionRate, Impulse, Mass, Stiffness, ThermalEnergy, TimeStep};
mod forcing;
pub use forcing::{BathStep, InvalidForcing, LangevinBath};

mod spring;
pub use spring::{InvalidStiffness, LinearSpring, spring_force};
/// Shared mathematical types, including the selected runtime when enabled.
pub use staged_math as math;

#[cfg(feature = "chain")]
mod chain;
#[cfg(feature = "state")]
mod state;
#[cfg(feature = "chain")]
pub use chain::{Dynamics, LangevinDynamics, SpringChain};
#[cfg(feature = "state")]
pub use math::{Axis, Error, Result, RungeKutta4, compute};
#[cfg(feature = "state")]
pub use state::{Convention, Dimensional, Dimensionless, Displacement, Model, Velocity};

#[cfg(feature = "particles")]
mod particle_dynamics;
#[cfg(feature = "particles")]
pub use particle_dynamics::{ParticleDynamics, ParticleProposal, ParticleStep};
/// CPU work profile identity for a complete typed radial RK4 transition.
#[cfg(feature = "parallel")]
pub const RADIAL_RK4_WORKLOAD: &str = "radial-rk4";
/// CPU work profile identity for motion, selection and persistent spring impulses.
#[cfg(feature = "parallel")]
pub const NETWORK_RK4_WORKLOAD: &str = "spring-network-rk4";
#[cfg(feature = "particles")]
mod particle_fields;
#[cfg(feature = "particles")]
pub use particle_fields::{Masses, ParticleFields, Positions, SimulationTime, Velocities};

#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
mod cuda_local;
#[cfg(feature = "cuda")]
mod cuda_stage;

#[cfg(all(feature = "cuda", feature = "particles"))]
mod cuda_particles;

#[cfg(feature = "particles")]
mod network;
#[cfg(feature = "particles")]
pub use network::SpringNetwork;
#[cfg(feature = "particles")]
mod network_dynamics;

#[cfg(all(feature = "cuda", feature = "particles"))]
mod cuda_network;
