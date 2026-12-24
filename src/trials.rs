//! Indexed trials at a connection boundary. The model supplies the probability
//! for each check and controls how the boundary number advances.

use crate::{
    ConnectionId, FormationCandidate,
    math::random::{ExperimentRng, HostSample, Purpose, RandomError, RandomEvent, SampleStep},
};
use std::{error, fmt, marker::PhantomData};

/// Model-assigned correspondence between connection lifetimes in paired
/// cases. Keep this separate from each run's local [ConnectionId].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ConnectionPairingKey(pub u64);

/// A finite, dimensionless probability for one boundary check.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConnectionProbability(f64);

/// A proposed connection probability lies outside the closed unit interval.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InvalidProbability;

impl fmt::Display for InvalidProbability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("expected a finite probability between zero and one inclusive")
    }
}
impl error::Error for InvalidProbability {}

impl ConnectionProbability {
    /// Validate the probability explicitly. No time or rate conversion is applied.
    pub fn new(p: f64) -> Result<Self, InvalidProbability> {
        if (0.0..=1.0).contains(&p) {
            Ok(Self(p))
        } else {
            Err(InvalidProbability)
        }
    }
}

/// The two registered uniform purposes for one connection law. Give
/// independent laws separate names in the experiment registry.
///
/// ```
/// use staged_physics::{ConnectionEvents, ConnectionId, ConnectionProbability};
/// use staged_physics::math::random::{ExperimentRng, Stream};
/// let events = ConnectionEvents::default();
/// let experiment = ExperimentRng::splitmix64_v1(
///     71, [Stream::independent("chain", 0)], events.purposes(),
/// )?;
/// let stream = events.bind(&experiment, "chain", 0)?;
/// let off = ConnectionProbability::new(0.25)?;
/// assert!(!stream.at(0).breakage(ConnectionId(17), off));
/// assert!(stream.at(1).breakage(ConnectionId(17), off));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct ConnectionEvents<'a> {
    /// Draw for a possible formation, before assignment of a lifetime ID.
    pub formation: &'a str,
    /// Draw for the possible end of an existing lifetime.
    pub breakage: &'a str,
}

impl Default for ConnectionEvents<'static> {
    fn default() -> Self {
        Self {
            formation: "staged_physics.connection.formation.v1",
            breakage: "staged_physics.connection.breakage.v1",
        }
    }
}

impl<'a> ConnectionEvents<'a> {
    /// Register both typed samples with the experiment before running it.
    pub fn purposes(self) -> [Purpose<'a>; 2] {
        [self.formation, self.breakage].map(|name| Purpose::named(name).unit_f64(0).purpose())
    }

    /// Bind an independent case. Breakage draws take local lifetime IDs.
    /// Use [Self::bind_paired] for a case sharing draws with another run.
    pub fn bind(
        self,
        experiment: &ExperimentRng,
        case: &str,
        replicate: u64,
    ) -> Result<ConnectionStream<impl Fn(RandomEvent) -> f64 + Copy + use<'a>>, RandomError> {
        self.bind_for(experiment, case, replicate, false)
    }

    /// Bind a paired case. Breakage draws require an explicit correspondence
    /// key. Formation draws still take the model's proposal key.
    ///
    /// ```compile_fail
    /// use staged_physics::{ConnectionEvents, ConnectionId, ConnectionProbability};
    /// use staged_physics::math::random::ExperimentRng;
    /// fn wrong(experiment: &ExperimentRng, off: ConnectionProbability) {
    ///     let stream = ConnectionEvents::default().bind_paired(experiment, "A", 0).unwrap();
    ///     stream.at(12).breakage(ConnectionId(18), off);
    /// }
    /// ```
    pub fn bind_paired(
        self,
        experiment: &ExperimentRng,
        case: &str,
        replicate: u64,
    ) -> Result<
        ConnectionStream<impl Fn(RandomEvent) -> f64 + Copy + use<'a>, ConnectionPairingKey>,
        RandomError,
    > {
        self.bind_for(experiment, case, replicate, true)
    }

    // Check the mode once at binding. The key type carries it through the hot loop.
    fn bind_for<K>(
        self,
        experiment: &ExperimentRng,
        case: &str,
        replicate: u64,
        paired: bool,
    ) -> Result<ConnectionStream<impl Fn(RandomEvent) -> f64 + Copy + use<'a, K>, K>, RandomError>
    {
        if self.formation == self.breakage {
            return Err(RandomError::PurposeCollision);
        }
        let bind = |name: &'a str| {
            experiment
                .bind(case, replicate, Purpose::named(name).unit_f64(0))?
                .host()
        };
        let formation = bind(self.formation)?;
        let breakage = bind(self.breakage)?;
        if experiment.pairing_group(case, replicate)?.is_some() != paired {
            return Err(RandomError::InconsistentPairing);
        }
        Ok(ConnectionStream {
            formation,
            breakage,
            key: PhantomData,
        })
    }
}

/// A pair of bound host samplers with no mutable generator state.
#[derive(Clone, Copy)]
pub struct ConnectionStream<F, K = ConnectionId> {
    formation: HostSample<F>,
    breakage: HostSample<F>,
    key: PhantomData<K>,
}

impl<F: Copy, K> ConnectionStream<F, K> {
    /// Prepare the two shared prefixes once per logical boundary. Reuse the
    /// same number on retry. Advance only with the accepted model state.
    pub fn at(self, boundary: u64) -> ConnectionDraws<F, K> {
        ConnectionDraws {
            formation: self.formation.at(boundary),
            breakage: self.breakage.at(boundary),
            key: PhantomData,
        }
    }
}

/// Reordering input rows or skipping unrelated events leaves these draws
/// unchanged. Uniforms use the high 53 bits of indexed word zero.
#[derive(Clone, Copy)]
pub struct ConnectionDraws<F, K = ConnectionId> {
    formation: SampleStep<F>,
    breakage: SampleStep<F>,
    key: PhantomData<K>,
}

impl<F: Fn(RandomEvent) -> f64, K> ConnectionDraws<F, K> {
    /// A successful trial admits a proposal to competition for available sites.
    #[inline]
    pub fn formation(&self, event: &FormationCandidate, p: ConnectionProbability) -> bool {
        self.formation.sample(event.key, 0) < p.0
    }
}

impl<F: Fn(RandomEvent) -> f64> ConnectionDraws<F, ConnectionId> {
    /// Test a live connection by local lifetime ID in an independent case.
    #[inline]
    pub fn breakage(&self, id: ConnectionId, p: ConnectionProbability) -> bool {
        self.breakage.sample(id.0, 0) < p.0
    }
}

impl<F: Fn(RandomEvent) -> f64> ConnectionDraws<F, ConnectionPairingKey> {
    /// Test the lifetime corresponding to this key across paired cases.
    #[inline]
    pub fn breakage(&self, key: ConnectionPairingKey, p: ConnectionProbability) -> bool {
        self.breakage.sample(key.0, 0) < p.0
    }
}
