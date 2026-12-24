//! A read-only proposal for one connection boundary. The surrounding
//! transition publishes motion, lifetime state, IDs and event progress.

use crate::{
    CapacityError, Connection, ConnectionCapacity, ConnectionId, FormationCandidate, FormationRule,
    FormationSelector, SelectionError,
    math::{Pair, PairMode},
};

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
        self.prepare(active, capacities)?;
        for &row in &self.order {
            let link = &active[row];
            if breaks(link) {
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

    // Validate lifetime identity before using it as a sampling coordinate.
    // Only survivors count against the new capacity limits.
    fn prepare<const D: usize>(
        &mut self,
        active: &[Connection<D>],
        capacities: &[ConnectionCapacity<'_>],
    ) -> Result<(), SelectionError> {
        if let Some(i) = active
            .iter()
            .flat_map(|c| c.pair().endpoints())
            .filter(|&i| i >= self.particles)
            .min()
        {
            return Err(CapacityError::MissingParticle(i).into());
        }
        if capacities
            .iter()
            .any(|c| !matches!(c, ConnectionCapacity::Incident(_)))
            && active.iter().any(|c| c.pair().mode() != PairMode::Directed)
        {
            return Err(CapacityError::DirectionRequired.into());
        }
        self.order.clear();
        self.breakages.clear();
        self.survivors.clear();
        self.order
            .try_reserve(active.len())
            .map_err(|_| SelectionError::AllocationFailed)?;
        self.breakages
            .try_reserve(active.len())
            .map_err(|_| SelectionError::AllocationFailed)?;
        self.survivors
            .try_reserve(active.len())
            .map_err(|_| SelectionError::AllocationFailed)?;
        self.order.extend(0..active.len());
        self.order.sort_unstable_by_key(|&i| active[i].id());
        if let Some(w) = self
            .order
            .windows(2)
            .find(|w| active[w[0]].id() == active[w[1]].id())
        {
            return Err(SelectionError::DuplicateId(active[w[0]].id()));
        }
        Ok(())
    }
}
