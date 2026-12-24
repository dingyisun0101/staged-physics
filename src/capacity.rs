//! Physical limits shared by connections in one logical point set.
//! Checking a proposed set neither chooses winners nor issues connection IDs.

use crate::math::{Pair, PairMode};
use std::{error, fmt};

/// One model-declared limit per logical particle. Apply each constraint to
/// exactly the connections sharing that resource. Unconstrained laws can
/// omit this operation and its workspace entirely.
///
/// ```
/// use staged_physics::{CapacityError, ConnectionCapacity, math::PairMode};
/// let ab = PairMode::Unordered.pair(0, 1).unwrap();
/// let ac = PairMode::Unordered.pair(0, 2).unwrap();
/// let sites = ConnectionCapacity::Incident(&[1, 1, 1]);
/// let mut scratch = [0; 3];
/// sites.check([ab], &mut scratch)?;
/// sites.check([ac], &mut scratch)?;
/// assert_eq!(sites.check([ab, ac], &mut scratch),
///            Err(CapacityError::Exceeded { particle: 0, limit: 1 }));
/// # Ok::<(), CapacityError>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub enum ConnectionCapacity<'a> {
    /// Each connection uses one site at each endpoint, regardless of direction.
    Incident(&'a [u64]),
    /// Each directed connection uses one site at its source.
    Outgoing(&'a [u64]),
    /// Each directed connection uses one site at its target.
    Incoming(&'a [u64]),
}

/// A proposed set is over capacity or the capacity declaration is incompatible.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CapacityError {
    /// Scratch must have exactly one counter per declared particle.
    WorkspaceSize,
    /// An endpoint is outside the declared logical point set.
    MissingParticle(usize),
    /// Source and target limits require directed keys.
    DirectionRequired,
    /// The complete proposed set needs more sites than the model allows.
    Exceeded {
        /// Lowest logical index with insufficient capacity.
        particle: usize,
        /// Model limit at this particle.
        limit: u64,
    },
}

impl fmt::Display for CapacityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WorkspaceSize => f.write_str("expected one capacity counter per particle"),
            Self::MissingParticle(i) => write!(f, "missing capacity for particle {i}"),
            Self::DirectionRequired => {
                f.write_str("incoming and outgoing limits require directed pairs")
            }
            Self::Exceeded { particle, limit } => write!(
                f,
                "particle {particle} exceeds its limit of {limit} connections"
            ),
        }
    }
}
impl error::Error for CapacityError {}

impl ConnectionCapacity<'_> {
    /// Check the entire proposed active set, including every surviving link.
    /// Pass one key per lifetime. Repeated keys consume distinct sites.
    /// The scratch is reset on entry and can be reused after success or failure.
    /// On success it holds the exact number of occupied sites per particle.
    /// Input order never selects a winner or changes the reported conflict.
    pub fn check(
        self,
        active: impl IntoIterator<Item = Pair>,
        scratch: &mut [u64],
    ) -> Result<(), CapacityError> {
        let limits = match self {
            Self::Incident(limits) | Self::Incoming(limits) | Self::Outgoing(limits) => limits,
        };
        if scratch.len() != limits.len() {
            return Err(CapacityError::WorkspaceSize);
        }
        scratch.fill(0);
        // Keep conflicts separate from malformed inputs. A full particle must
        // never mask a bad endpoint later in the traversal.
        let mut missing = None;
        let mut undirected = false;
        let mut exceeded = None;
        let mut count = |i: usize| {
            if scratch[i] == limits[i] {
                // Stop counting this particle at its limit, even for u64::MAX.
                exceeded = Some(exceeded.map_or(i, |old: usize| old.min(i)));
            } else {
                scratch[i] += 1;
            }
        };
        for pair in active {
            let [a, b] = pair.endpoints();
            if a >= limits.len() || b >= limits.len() {
                let i = if a >= limits.len() && b >= limits.len() {
                    a.min(b)
                } else {
                    a.max(b)
                };
                missing = Some(missing.map_or(i, |old: usize| old.min(i)));
                continue;
            }
            match self {
                Self::Incident(_) => {
                    count(a);
                    count(b);
                }
                _ if pair.mode() != PairMode::Directed => undirected = true,
                Self::Outgoing(_) => count(a),
                Self::Incoming(_) => count(b),
            }
        }
        if let Some(i) = missing {
            return Err(CapacityError::MissingParticle(i));
        }
        if undirected {
            return Err(CapacityError::DirectionRequired);
        }
        if let Some(particle) = exceeded {
            return Err(CapacityError::Exceeded {
                particle,
                limit: limits[particle],
            });
        }
        Ok(())
    }
}
