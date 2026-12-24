//! Optional momentum changes after resolving a connection boundary. The
//! same physical state supplies every contribution before any velocity changes.

use crate::{
    Connection, ConnectionChanges, ConnectionError, ConnectionPairingKey, FormationCandidate,
    Impulse, InvalidForcing, Mass, math::Pair,
};
use std::{error, fmt};

/// One event that passed the boundary's membership and capacity decisions.
#[derive(Clone, Copy, Debug)]
pub enum ConnectionEvent<'a, const D: usize> {
    /// A retiring lifetime, still readable with its original image.
    Breakage {
        /// The local connection before retirement.
        link: &'a Connection<D>,
        /// Correspondence in a paired experiment.
        pairing_key: Option<ConnectionPairingKey>,
    },
    /// An accepted formation before assigning its lifetime ID.
    Formation(&'a FormationCandidate),
}

impl<const D: usize> ConnectionEvent<'_, D> {
    /// Endpoint order for both the law and the resulting momentum changes.
    pub fn pair(self) -> Pair {
        match self {
            Self::Breakage { link, .. } => link.pair(),
            Self::Formation(event) => event.pair,
        }
    }
}

impl<'a, const D: usize> ConnectionChanges<'a, D> {
    /// Visit accepted events in the arithmetic order of the impulse law.
    /// Retired lifetimes retain their original images and any pairing keys.
    pub fn events(&self) -> impl Iterator<Item = ConnectionEvent<'a, D>> + '_ {
        let breaks = self
            .retired()
            .map(|(link, pairing_key)| ConnectionEvent::Breakage { link, pairing_key });
        breaks.chain(self.formations().iter().map(ConnectionEvent::Formation))
    }
}

/// Momentum changes in endpoint order. A directed law may act on only one
/// endpoint. A closed pair can use [Self::balanced] for equal and opposite jumps.
#[derive(Clone, Copy, Debug)]
pub struct PairImpulse<const D: usize> {
    /// First endpoint, or source of a directed connection.
    pub first: [Impulse; D],
    /// Second endpoint, or target of a directed connection.
    pub second: [Impulse; D],
}

impl<const D: usize> PairImpulse<D> {
    /// This event contributes no momentum change.
    pub const NONE: Self = Self {
        first: [Impulse(0.0); D],
        second: [Impulse(0.0); D],
    };

    /// Specify the jump on the second endpoint. The first receives its negative.
    pub fn balanced(second: [Impulse; D]) -> Self {
        Self {
            first: second.map(|Impulse(j)| Impulse(-j)),
            second,
        }
    }
}

/// The entire boundary proposal must be discarded on error.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConnectionImpulseError {
    /// The particle counts differ or there are no spatial components.
    Shape,
    /// Scratch storage cannot be allocated.
    AllocationFailed,
    /// A physical law rejected the event.
    Law(&'static str),
    /// A law could not evaluate the connection geometry.
    Connection(ConnectionError),
    /// A component of an impulse or its ordered sum is non-finite.
    NonFiniteImpulse(usize),
    /// A mass or velocity failed the standalone jump law.
    Motion(usize, InvalidForcing),
}

impl From<ConnectionError> for ConnectionImpulseError {
    fn from(error: ConnectionError) -> Self {
        Self::Connection(error)
    }
}

impl fmt::Display for ConnectionImpulseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape => f.write_str("expected matching particle counts and positive dimension"),
            Self::AllocationFailed => f.write_str("cannot allocate connection impulse workspace"),
            Self::Law(reason) => f.write_str(reason),
            Self::Connection(e) => e.fmt(f),
            Self::NonFiniteImpulse(i) => write!(f, "non-finite impulse at particle {i}"),
            Self::Motion(i, error) => write!(f, "invalid motion at particle {i} ({error})"),
        }
    }
}
impl error::Error for ConnectionImpulseError {}

/// Optional native workspace. One buffer holds ordered momentum sums and
/// then the candidate velocities. Reuse it across calls, including after error.
pub struct ConnectionImpulses<const D: usize> {
    buffer: Vec<[f64; D]>,
}

impl<const D: usize> ConnectionImpulses<D> {
    /// Bytes for the shared momentum and velocity table.
    pub fn storage_bytes(particles: usize) -> Result<usize, ConnectionImpulseError> {
        if D == 0 {
            return Err(ConnectionImpulseError::Shape);
        }
        std::alloc::Layout::array::<[f64; D]>(particles)
            .map(|layout| layout.size())
            .map_err(|_| ConnectionImpulseError::AllocationFailed)
    }

    /// Allocate one vector per logical particle only for models using impulses.
    pub fn new(particles: usize) -> Result<Self, ConnectionImpulseError> {
        if D == 0 {
            return Err(ConnectionImpulseError::Shape);
        }
        let mut buffer = Vec::new();
        buffer
            .try_reserve_exact(particles)
            .map_err(|_| ConnectionImpulseError::AllocationFailed)?;
        buffer.resize(particles, [0.0; D]);
        Ok(Self { buffer })
    }

    /// Evaluate a pure law once per accepted event, first by increasing retired
    /// ID and then by formation rank. Read the same pre-jump velocities for
    /// every event. Commit the returned proposal with the connection changes.
    pub fn velocities<'a>(
        &mut self,
        changes: &ConnectionChanges<'a, D>,
        masses: &[Mass],
        before: &[[f64; D]],
        law: impl Fn(ConnectionEvent<'a, D>) -> Result<PairImpulse<D>, ConnectionImpulseError>,
    ) -> Result<&[[f64; D]], ConnectionImpulseError> {
        self.apply(changes, crate::MassValues::native(masses), before, law)
    }

    /// Apply the same ordered impulse law to a native or deferred endpoint.
    /// The mass and velocity tables come from that single validated view.
    pub fn velocities_for<'a>(
        &mut self,
        changes: &ConnectionChanges<'a, D>,
        particles: crate::Particles<'_, D>,
        law: impl Fn(ConnectionEvent<'a, D>) -> Result<PairImpulse<D>, ConnectionImpulseError>,
    ) -> Result<&[[f64; D]], ConnectionImpulseError> {
        self.apply(changes, particles.masses(), particles.velocities(), law)
    }

    fn apply<'a>(
        &mut self,
        changes: &ConnectionChanges<'a, D>,
        masses: crate::MassValues<'_>,
        before: &[[f64; D]],
        law: impl Fn(ConnectionEvent<'a, D>) -> Result<PairImpulse<D>, ConnectionImpulseError>,
    ) -> Result<&[[f64; D]], ConnectionImpulseError> {
        if changes.particles != self.buffer.len()
            || masses.len() != changes.particles
            || before.len() != changes.particles
        {
            return Err(ConnectionImpulseError::Shape);
        }
        self.momentum(changes, law)?;
        for (i, total) in self.buffer.iter_mut().enumerate() {
            let mass = masses.at(i);
            for (value, &v) in total.iter_mut().zip(&before[i]) {
                *value = Impulse(*value)
                    .apply(mass, v)
                    .map_err(|e| ConnectionImpulseError::Motion(i, e))?;
            }
        }
        Ok(&self.buffer)
    }

    /// Sum momentum by logical particle before dividing by mass. A mixed
    /// provider can apply the same sums directly to resident velocities.
    pub fn momentum<'a>(
        &mut self,
        changes: &ConnectionChanges<'a, D>,
        law: impl Fn(ConnectionEvent<'a, D>) -> Result<PairImpulse<D>, ConnectionImpulseError>,
    ) -> Result<&[[f64; D]], ConnectionImpulseError> {
        if changes.particles != self.buffer.len() {
            return Err(ConnectionImpulseError::Shape);
        }
        self.buffer.fill([0.0; D]);
        for event in changes.events() {
            let [a, b] = event.pair().endpoints();
            let impulse = law(event)?;
            self.accumulate(a, impulse.first)?;
            self.accumulate(b, impulse.second)?;
        }
        Ok(&self.buffer)
    }

    // Check every partial sum before it can influence a published state.
    fn accumulate(
        &mut self,
        particle: usize,
        impulse: [Impulse; D],
    ) -> Result<(), ConnectionImpulseError> {
        let total = self
            .buffer
            .get_mut(particle)
            .ok_or(ConnectionImpulseError::Shape)?;
        for (sum, Impulse(j)) in total.iter_mut().zip(impulse) {
            *sum += j;
            if !sum.is_finite() {
                return Err(ConnectionImpulseError::NonFiniteImpulse(particle));
            }
        }
        Ok(())
    }
}
