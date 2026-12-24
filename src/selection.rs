//! Resolve competition for sites after breakage and before assigning IDs.

use crate::{
    CapacityError, ConnectionCapacity, ConnectionId, ConnectionPairingKey, FormationRule,
    math::{DegreeLimits, MatchingError, Pair, PairMatcher, PairMode},
};
use std::{cmp::Reverse, error, fmt};

/// One eligible formation. Two events may refer to the same endpoint pair.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FormationCandidate {
    /// Stable model event key unique within this selection. Lower keys win ties.
    pub key: u64,
    /// Logical endpoints of the proposed link.
    pub pair: Pair,
    /// Model rank. Larger priorities come first.
    pub priority: i64,
}

/// A malformed selection or an infeasible set of surviving connections.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SelectionError {
    /// An invalid endpoint, incompatible constraint or overfull survivor set.
    Capacity(CapacityError),
    /// Two proposed formations have the same event key.
    DuplicateKey(u64),
    /// Two live connections have the same lifetime ID.
    DuplicateId(ConnectionId),
    /// Two live connections claim the same paired event coordinate.
    DuplicatePairingKey(ConnectionPairingKey),
    /// A bounded workspace cannot handle this count or selection rule.
    WorkspaceExceeded,
    /// The requested scratch space cannot be represented or allocated.
    AllocationFailed,
}

impl fmt::Display for SelectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Capacity(e) => e.fmt(f),
            Self::DuplicateKey(key) => write!(f, "duplicate formation event key {key}"),
            Self::DuplicateId(id) => write!(f, "duplicate connection ID {}", id.0),
            Self::DuplicatePairingKey(key) => {
                write!(f, "duplicate connection pairing key {}", key.0)
            }
            Self::WorkspaceExceeded => f.write_str("connection workspace bound exceeded"),
            Self::AllocationFailed => f.write_str("cannot allocate formation workspace"),
        }
    }
}
impl error::Error for SelectionError {}

impl From<CapacityError> for SelectionError {
    fn from(e: CapacityError) -> Self {
        Self::Capacity(e)
    }
}

impl From<MatchingError> for SelectionError {
    fn from(error: MatchingError) -> Self {
        match error {
            MatchingError::MissingEndpoint(i) => CapacityError::MissingParticle(i).into(),
            MatchingError::AllocationFailed => Self::AllocationFailed,
            MatchingError::WorkspaceExceeded => Self::WorkspaceExceeded,
        }
    }
}

// Numerical storage counts exclude vector descriptors and allocator overhead.
pub(super) fn table<T>(len: usize) -> Result<usize, SelectionError> {
    std::alloc::Layout::array::<T>(len)
        .map(|layout| layout.size())
        .map_err(|_| SelectionError::AllocationFailed)
}

pub(super) fn total(bytes: &[usize]) -> Result<usize, SelectionError> {
    bytes
        .iter()
        .try_fold(0_usize, |sum, &n| sum.checked_add(n))
        .ok_or(SelectionError::AllocationFailed)
}

pub(super) fn reserved<T>(count: usize) -> Result<Vec<T>, SelectionError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| SelectionError::AllocationFailed)?;
    Ok(values)
}

/// Reusable native workspace for one logical particle set.
pub struct FormationSelector {
    bounds: Option<(FormationRule, usize)>,
    limits: Vec<DegreeLimits>,
    used: Vec<u64>,
    ranked: Vec<FormationCandidate>,
    pairs: Vec<Pair>,
    matcher: PairMatcher,
}

impl FormationSelector {
    /// Prepare for a fixed particle count. Candidate buffers grow on demand.
    pub fn new(particles: usize) -> Result<Self, SelectionError> {
        let mut limits = reserved(particles)?;
        let mut used = reserved(particles)?;
        limits.resize(particles, DegreeLimits::default());
        used.resize(particles, 0);
        Ok(Self {
            bounds: None,
            limits,
            used,
            ranked: Vec::new(),
            pairs: Vec::new(),
            matcher: PairMatcher::default(),
        })
    }

    /// Maximum logical bytes for [Self::bounded], including the matching solver.
    pub fn storage_bytes(
        rule: FormationRule,
        particles: usize,
        candidates: usize,
    ) -> Result<usize, SelectionError> {
        total(&[
            table::<DegreeLimits>(particles)?,
            table::<u64>(particles)?,
            table::<FormationCandidate>(candidates)?,
            table::<Pair>(candidates)?,
            PairMatcher::storage_bytes(rule, particles, candidates)?,
        ])
    }

    /// Reserve for all proposals, including those rejected by their trial.
    /// Maximum cardinality also has sufficient storage for priority.
    pub fn bounded(
        rule: FormationRule,
        particles: usize,
        candidates: usize,
    ) -> Result<Self, SelectionError> {
        let mut work = Self::new(particles)?;
        work.bounds = Some((rule, candidates));
        work.ranked = reserved(candidates)?;
        work.pairs = reserved(candidates)?;
        work.matcher = PairMatcher::bounded(rule, particles, candidates)?;
        Ok(work)
    }

    // Check before invoking any event law, even when all trials could fail.
    pub(super) fn admit(&self, rule: FormationRule, count: usize) -> Result<(), SelectionError> {
        if let Some((supported, max)) = self.bounds
            && (count > max || (supported == FormationRule::Priority && rule != supported))
        {
            return Err(SelectionError::WorkspaceExceeded);
        }
        Ok(())
    }

    /// Return only the newly accepted events in descending priority, then
    /// ascending key order. Every supplied limit applies to the entire batch.
    /// Pass one pair per surviving lifetime, including links outside search
    /// range. The caller assigns IDs only after successful selection.
    pub fn select(
        &mut self,
        rule: FormationRule,
        capacities: &[ConnectionCapacity<'_>],
        survivors: &[Pair],
        candidates: &[FormationCandidate],
    ) -> Result<&[FormationCandidate], SelectionError> {
        self.admit(rule, candidates.len())?;
        self.select_if(rule, capacities, survivors, candidates, |_| true)
    }

    // Validate even those proposals that will fail their individual trials.
    // Only successful attempts participate in ranking and matching.
    pub(super) fn select_if(
        &mut self,
        rule: FormationRule,
        capacities: &[ConnectionCapacity<'_>],
        survivors: &[Pair],
        candidates: &[FormationCandidate],
        attempt: impl Fn(&FormationCandidate) -> bool,
    ) -> Result<&[FormationCandidate], SelectionError> {
        let particles = self.limits.len();
        if let Some(i) = survivors
            .iter()
            .copied()
            .chain(candidates.iter().map(|c| c.pair))
            .flat_map(Pair::endpoints)
            .filter(|&i| i >= particles)
            .min()
        {
            return Err(CapacityError::MissingParticle(i).into());
        }
        self.reserve_survivors(capacities, survivors, candidates)?;
        self.ranked.clear();
        self.ranked
            .try_reserve(candidates.len())
            .map_err(|_| SelectionError::AllocationFailed)?;
        self.ranked.extend_from_slice(candidates);
        self.ranked.sort_unstable_by_key(|c| c.key);
        if let Some(duplicate) = self.ranked.windows(2).find(|w| w[0].key == w[1].key) {
            return Err(SelectionError::DuplicateKey(duplicate[0].key));
        }
        self.ranked.retain(attempt);
        self.ranked
            .sort_unstable_by_key(|c| (Reverse(c.priority), c.key));
        if capacities.is_empty() {
            return Ok(&self.ranked);
        }
        self.pairs.clear();
        self.pairs
            .try_reserve(self.ranked.len())
            .map_err(|_| SelectionError::AllocationFailed)?;
        self.pairs.extend(self.ranked.iter().map(|c| c.pair));
        let accepted = self.matcher.select(rule, &self.limits, &self.pairs)?;
        let mut mask = accepted.iter();
        self.ranked
            .retain(|_| *mask.next().expect("one decision per ranked candidate"));
        Ok(&self.ranked)
    }

    // All constraints see exactly the same incumbent set. Multiple bounds
    // on a role intersect, so their minimum remaining capacity applies.
    fn reserve_survivors(
        &mut self,
        capacities: &[ConnectionCapacity<'_>],
        survivors: &[Pair],
        candidates: &[FormationCandidate],
    ) -> Result<(), SelectionError> {
        use ConnectionCapacity::{Incident, Incoming, Outgoing};
        if capacities.is_empty() {
            return Ok(());
        }
        if capacities.iter().any(|c| !matches!(c, Incident(_)))
            && candidates
                .iter()
                .any(|c| c.pair.mode() != PairMode::Directed)
        {
            return Err(CapacityError::DirectionRequired.into());
        }
        self.limits.fill(DegreeLimits::default());
        for &capacity in capacities {
            capacity.check(survivors.iter().copied(), &mut self.used)?;
            for (i, bound) in self.limits.iter_mut().enumerate() {
                let (remaining, limits) = match capacity {
                    Incident(limits) => (&mut bound.incident, limits),
                    Outgoing(limits) => (&mut bound.outgoing, limits),
                    Incoming(limits) => (&mut bound.incoming, limits),
                };
                *remaining = (*remaining).min(limits[i] - self.used[i]);
            }
        }
        Ok(())
    }
}
