//! A read-only proposal for one connection boundary. The surrounding
//! transition publishes motion, lifetime state, IDs and event progress.

use crate::{
    CapacityError, Connection, ConnectionCapacity, ConnectionId, ConnectionPairingKey,
    FormationCandidate, FormationRule, FormationSelector, SelectionError,
    math::{Pair, PairMode},
};

/// One live connection and its experimental correspondence. Store and
/// checkpoint these together. Independent runs use [Connection] directly.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PairedConnection<const D: usize> {
    /// Local physical state, including the ID used when a link breaks.
    pub link: Connection<D>,
    /// Shared logical item for breakage in the paired experiment.
    pub key: ConnectionPairingKey,
}

/// Read the physical state independently of any sampling metadata.
trait Row<const D: usize> {
    fn link(&self) -> &Connection<D>;
}

impl<const D: usize> Row<D> for Connection<D> {
    fn link(&self) -> &Connection<D> {
        self
    }
}

impl<const D: usize> Row<D> for PairedConnection<D> {
    fn link(&self) -> &Connection<D> {
        &self.link
    }
}

/// Changes to apply together after all checks and ID assignments succeed.
#[derive(Debug, PartialEq, Eq)]
pub struct ConnectionChanges<'a> {
    /// Retired lifetimes in ascending ID order.
    pub breakages: &'a [ConnectionId],
    /// Accepted new events in priority and key order, still without IDs.
    pub formations: &'a [FormationCandidate],
}

/// Reusable scratch for one set of competing connections. Each call starts
/// from the supplied active lifetimes, including those outside search range.
pub struct ConnectionBoundary {
    particles: usize,
    selector: FormationSelector,
    order: Vec<usize>,
    breakages: Vec<ConnectionId>,
    survivors: Vec<Pair>,
}

impl ConnectionBoundary {
    /// Prepare for a fixed particle count. Storage for links grows on demand.
    pub fn new(particles: usize) -> Result<Self, SelectionError> {
        Ok(Self {
            particles,
            selector: FormationSelector::new(particles)?,
            order: Vec::new(),
            breakages: Vec::new(),
            survivors: Vec::new(),
        })
    }

    /// Evaluate pure model predicates on the same boundary state. A successful
    /// breakage releases sites before successful attempts compete for them.
    /// Reuse the same indexed draws on retry. This operation never assigns IDs.
    pub fn resolve<const D: usize>(
        &mut self,
        rule: FormationRule,
        capacities: &[ConnectionCapacity<'_>],
        active: &[Connection<D>],
        candidates: &[FormationCandidate],
        breaks: impl Fn(&Connection<D>) -> bool,
        attempts: impl Fn(&FormationCandidate) -> bool,
    ) -> Result<ConnectionChanges<'_>, SelectionError> {
        self.prepare(active.len())?;
        self.resolve_rows(rule, capacities, active, candidates, breaks, attempts)
    }

    /// Validate paired correspondence before testing any link. Supply one
    /// key per active lifetime. Each reported breakage retains its local ID.
    pub fn resolve_paired<const D: usize>(
        &mut self,
        rule: FormationRule,
        capacities: &[ConnectionCapacity<'_>],
        active: &[PairedConnection<D>],
        candidates: &[FormationCandidate],
        breaks: impl Fn(&PairedConnection<D>) -> bool,
        attempts: impl Fn(&FormationCandidate) -> bool,
    ) -> Result<ConnectionChanges<'_>, SelectionError> {
        self.prepare(active.len())?;
        self.order.sort_unstable_by_key(|&i| active[i].key);
        if let Some(w) = self
            .order
            .windows(2)
            .find(|w| active[w[0]].key == active[w[1]].key)
        {
            return Err(SelectionError::DuplicatePairingKey(active[w[0]].key));
        }
        self.resolve_rows(rule, capacities, active, candidates, breaks, attempts)
    }

    // Pairing changes only the trial coordinate. Validation, publication
    // order and the capacity calculation all operate on local connections.
    fn resolve_rows<const D: usize, R: Row<D>>(
        &mut self,
        rule: FormationRule,
        capacities: &[ConnectionCapacity<'_>],
        active: &[R],
        candidates: &[FormationCandidate],
        breaks: impl Fn(&R) -> bool,
        attempts: impl Fn(&FormationCandidate) -> bool,
    ) -> Result<ConnectionChanges<'_>, SelectionError> {
        self.validate(active, capacities)?;
        for &row in &self.order {
            let link = active[row].link();
            if breaks(&active[row]) {
                self.breakages.push(link.id());
            } else {
                self.survivors.push(link.pair());
            }
        }
        let formations =
            self.selector
                .select_if(rule, capacities, &self.survivors, candidates, attempts)?;
        Ok(ConnectionChanges {
            breakages: &self.breakages,
            formations,
        })
    }

    // Reuse one index buffer for both uniqueness checks.
    fn prepare(&mut self, count: usize) -> Result<(), SelectionError> {
        self.order.clear();
        self.breakages.clear();
        self.survivors.clear();
        self.order
            .try_reserve(count)
            .map_err(|_| SelectionError::AllocationFailed)?;
        self.breakages
            .try_reserve(count)
            .map_err(|_| SelectionError::AllocationFailed)?;
        self.survivors
            .try_reserve(count)
            .map_err(|_| SelectionError::AllocationFailed)?;
        self.order.extend(0..count);
        Ok(())
    }

    // Validate lifetime identity before using it as a sampling coordinate.
    // Only survivors count against the new capacity limits.
    fn validate<const D: usize, R: Row<D>>(
        &mut self,
        active: &[R],
        capacities: &[ConnectionCapacity<'_>],
    ) -> Result<(), SelectionError> {
        if let Some(i) = active
            .iter()
            .flat_map(|c| c.link().pair().endpoints())
            .filter(|&i| i >= self.particles)
            .min()
        {
            return Err(CapacityError::MissingParticle(i).into());
        }
        if capacities
            .iter()
            .any(|c| !matches!(c, ConnectionCapacity::Incident(_)))
            && active
                .iter()
                .any(|c| c.link().pair().mode() != PairMode::Directed)
        {
            return Err(CapacityError::DirectionRequired.into());
        }
        self.order.sort_unstable_by_key(|&i| active[i].link().id());
        if let Some(w) = self
            .order
            .windows(2)
            .find(|w| active[w[0]].link().id() == active[w[1]].link().id())
        {
            return Err(SelectionError::DuplicateId(active[w[0]].link().id()));
        }
        Ok(())
    }
}
