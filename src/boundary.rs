//! A read-only proposal for one connection boundary. The surrounding
//! transition publishes motion, lifetime state, IDs and event progress.

use crate::{
    CapacityError, Connection, ConnectionCapacity, ConnectionId, ConnectionPairingKey,
    FormationCandidate, FormationRule, FormationSelector, SelectionError,
    math::{Pair, PairMode},
    selection::{reserved, table, total},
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

/// Borrow the original rows so optional event laws can still inspect a
/// retired link's image and key. No copy of the connection table is needed.
#[derive(Clone, Copy, Debug)]
enum Active<'a, const D: usize> {
    Independent(&'a [Connection<D>]),
    Paired(&'a [PairedConnection<D>]),
}

/// Read the physical state independently of any sampling metadata.
trait Row<const D: usize>: Sized {
    fn link(&self) -> &Connection<D>;
    fn active(rows: &[Self]) -> Active<'_, D>;
}

impl<const D: usize> Row<D> for Connection<D> {
    fn link(&self) -> &Connection<D> {
        self
    }
    fn active(rows: &[Self]) -> Active<'_, D> {
        Active::Independent(rows)
    }
}

impl<const D: usize> Row<D> for PairedConnection<D> {
    fn link(&self) -> &Connection<D> {
        &self.link
    }
    fn active(rows: &[Self]) -> Active<'_, D> {
        Active::Paired(rows)
    }
}

/// Reusable index of live connections. Only the row permutation survives
/// between calls. Every returned view borrows the current lifetimes.
#[derive(Default)]
pub struct ConnectionOrder {
    bound: Option<usize>,
    rows: Vec<usize>,
}

/// Immutable view of live connections in ascending lifetime order.
#[derive(Clone, Copy, Debug)]
pub struct OrderedConnections<'a, const D: usize> {
    active: Active<'a, D>,
    rows: &'a [usize],
}

impl<'a, const D: usize> OrderedConnections<'a, D> {
    /// Read the physical links independently of experimental pairing.
    pub fn iter(self) -> impl ExactSizeIterator<Item = &'a Connection<D>> {
        self.entries().map(|(link, _)| link)
    }

    fn entries(
        self,
    ) -> impl ExactSizeIterator<Item = (&'a Connection<D>, Option<ConnectionPairingKey>)> {
        self.rows.iter().map(move |&i| match self.active {
            Active::Independent(links) => (&links[i], None),
            Active::Paired(links) => (&links[i].link, Some(links[i].key)),
        })
    }
}

impl ConnectionOrder {
    /// Maximum logical bytes of the row index for this number of live links.
    pub fn storage_bytes(active: usize) -> Result<usize, SelectionError> {
        table::<usize>(active)
    }

    /// Reserve once and reject more active rows before indexing them.
    pub fn bounded(active: usize) -> Result<Self, SelectionError> {
        Ok(Self {
            bound: Some(active),
            rows: reserved(active)?,
        })
    }

    /// Check unique IDs and index the supplied rows without moving the links.
    pub fn by_id<'a, const D: usize>(
        &'a mut self,
        links: &'a [Connection<D>],
    ) -> Result<OrderedConnections<'a, D>, SelectionError> {
        self.prepare(links.len())?;
        self.index(links)
    }

    /// Also check that each paired lifetime has its own correspondence key.
    pub fn paired_by_id<'a, const D: usize>(
        &'a mut self,
        links: &'a [PairedConnection<D>],
    ) -> Result<OrderedConnections<'a, D>, SelectionError> {
        self.prepare(links.len())?;
        self.check_keys(links)?;
        self.index(links)
    }

    /// Each sort, even one that finds a duplicate, leaves a permutation of
    /// all rows. A different length is the only reason to rebuild that set.
    fn prepare(&mut self, count: usize) -> Result<(), SelectionError> {
        if self.bound.is_some_and(|max| count > max) {
            return Err(SelectionError::WorkspaceExceeded);
        }
        if self.rows.len() == count {
            return Ok(());
        }
        self.rows.clear();
        self.rows
            .try_reserve(count)
            .map_err(|_| SelectionError::AllocationFailed)?;
        self.rows.extend(0..count);
        Ok(())
    }

    /// A strict increase certifies both order and uniqueness in one pass.
    /// After a row change, restore, or failed validation, sort if necessary
    /// and report the smallest duplicate independently of the old order.
    fn order_by<K: Ord>(&mut self, key: impl Fn(usize) -> K) -> Option<K> {
        if self.rows.iter().map(|&i| key(i)).is_sorted_by(|a, b| a < b) {
            return None;
        }
        self.rows.sort_unstable_by_key(|&i| key(i));
        self.rows.windows(2).find_map(|w| {
            let first = key(w[0]);
            (first == key(w[1])).then_some(first)
        })
    }

    fn check_keys<const D: usize>(
        &mut self,
        links: &[PairedConnection<D>],
    ) -> Result<(), SelectionError> {
        if let Some(key) = self.order_by(|i| links[i].key) {
            return Err(SelectionError::DuplicatePairingKey(key));
        }
        Ok(())
    }

    fn index<'a, const D: usize, R: Row<D>>(
        &'a mut self,
        active: &'a [R],
    ) -> Result<OrderedConnections<'a, D>, SelectionError> {
        if let Some(id) = self.order_by(|i| active[i].link().id()) {
            return Err(SelectionError::DuplicateId(id));
        }
        Ok(OrderedConnections {
            active: R::active(active),
            rows: &self.rows,
        })
    }
}

/// Changes to apply together after all checks and ID assignments succeed.
#[derive(Debug)]
pub struct ConnectionChanges<'a, const D: usize> {
    breakages: &'a [ConnectionId],
    formations: &'a [FormationCandidate],
    ordered: OrderedConnections<'a, D>,
    pub(super) particles: usize,
}

// Equality compares the decisions, independent of the input storage order.
impl<const D: usize> PartialEq for ConnectionChanges<'_, D> {
    fn eq(&self, other: &Self) -> bool {
        self.breakages == other.breakages && self.formations == other.formations
    }
}
impl<const D: usize> Eq for ConnectionChanges<'_, D> {}

impl<'a, const D: usize> ConnectionChanges<'a, D> {
    /// Retired lifetimes in ascending ID order.
    pub fn breakages(&self) -> &'a [ConnectionId] {
        self.breakages
    }

    /// Accepted new events in priority and key order, still without IDs.
    pub fn formations(&self) -> &'a [FormationCandidate] {
        self.formations
    }

    // Merge the two ID-ordered views only when an event law needs the old
    // connections. Ordinary membership checks do no extra traversal.
    pub(super) fn retired(
        &self,
    ) -> impl Iterator<Item = (&'a Connection<D>, Option<ConnectionPairingKey>)> + '_ {
        let mut rows = self.ordered.entries();
        self.breakages.iter().map(move |&id| {
            rows.find(|(link, _)| link.id() == id)
                .expect("validated retirements follow the same lifetime order")
        })
    }
}

/// Reusable scratch for one set of competing connections. Each call starts
/// from the supplied active lifetimes, including those outside search range.
pub struct ConnectionBoundary {
    particles: usize,
    selector: FormationSelector,
    order: ConnectionOrder,
    breakages: Vec<ConnectionId>,
    survivors: Vec<Pair>,
}

impl ConnectionBoundary {
    /// Prepare for a fixed particle count. Storage for links grows on demand.
    pub fn new(particles: usize) -> Result<Self, SelectionError> {
        Ok(Self {
            particles,
            selector: FormationSelector::new(particles)?,
            order: ConnectionOrder::default(),
            breakages: Vec::new(),
            survivors: Vec::new(),
        })
    }

    /// Maximum logical scratch bytes for [Self::bounded]. Input rows, candidate
    /// storage and optional impulses are separate allocations.
    pub fn storage_bytes(
        rule: FormationRule,
        particles: usize,
        active: usize,
        candidates: usize,
    ) -> Result<usize, SelectionError> {
        total(&[
            ConnectionOrder::storage_bytes(active)?,
            table::<ConnectionId>(active)?,
            table::<Pair>(active)?,
            FormationSelector::storage_bytes(rule, particles, candidates)?,
        ])
    }

    /// Reserve the largest simultaneous active and candidate sets. Exceeding
    /// a bound fails before any predicate runs. Never truncate a proposal.
    pub fn bounded(
        rule: FormationRule,
        particles: usize,
        active: usize,
        candidates: usize,
    ) -> Result<Self, SelectionError> {
        Ok(Self {
            particles,
            selector: FormationSelector::bounded(rule, particles, candidates)?,
            order: ConnectionOrder::bounded(active)?,
            breakages: reserved(active)?,
            survivors: reserved(active)?,
        })
    }

    /// Evaluate pure model predicates on the same boundary state. A successful
    /// breakage releases sites before successful attempts compete for them.
    /// Reuse the same indexed draws on retry. This operation never assigns IDs.
    pub fn resolve<'a, const D: usize>(
        &'a mut self,
        rule: FormationRule,
        capacities: &[ConnectionCapacity<'_>],
        active: &'a [Connection<D>],
        candidates: &[FormationCandidate],
        breaks: impl Fn(&Connection<D>) -> bool,
        attempts: impl Fn(&FormationCandidate) -> bool,
    ) -> Result<ConnectionChanges<'a, D>, SelectionError> {
        self.selector.admit(rule, candidates.len())?;
        self.prepare(active.len())?;
        self.resolve_rows(rule, capacities, active, candidates, breaks, attempts)
    }

    /// Validate paired correspondence before testing any link. Supply one
    /// key per active lifetime. Each reported breakage retains its local ID.
    pub fn resolve_paired<'a, const D: usize>(
        &'a mut self,
        rule: FormationRule,
        capacities: &[ConnectionCapacity<'_>],
        active: &'a [PairedConnection<D>],
        candidates: &[FormationCandidate],
        breaks: impl Fn(&PairedConnection<D>) -> bool,
        attempts: impl Fn(&FormationCandidate) -> bool,
    ) -> Result<ConnectionChanges<'a, D>, SelectionError> {
        self.selector.admit(rule, candidates.len())?;
        self.prepare(active.len())?;
        self.order.check_keys(active)?;
        self.resolve_rows(rule, capacities, active, candidates, breaks, attempts)
    }

    // Pairing changes only the trial coordinate. Validation, publication
    // order and the capacity calculation all operate on local connections.
    fn resolve_rows<'a, const D: usize, R: Row<D>>(
        &'a mut self,
        rule: FormationRule,
        capacities: &[ConnectionCapacity<'_>],
        active: &'a [R],
        candidates: &[FormationCandidate],
        breaks: impl Fn(&R) -> bool,
        attempts: impl Fn(&FormationCandidate) -> bool,
    ) -> Result<ConnectionChanges<'a, D>, SelectionError> {
        self.validate(active, capacities)?;
        let ordered = self.order.index(active)?;
        for &row in ordered.rows {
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
            ordered,
            particles: self.particles,
        })
    }

    // Reuse one index buffer for both uniqueness checks.
    fn prepare(&mut self, count: usize) -> Result<(), SelectionError> {
        self.order.prepare(count)?;
        self.breakages.clear();
        self.survivors.clear();
        self.breakages
            .try_reserve(count)
            .map_err(|_| SelectionError::AllocationFailed)?;
        self.survivors
            .try_reserve(count)
            .map_err(|_| SelectionError::AllocationFailed)?;
        Ok(())
    }

    // Validate endpoints and direction before invoking any model law.
    // Only survivors count against the new capacity limits.
    fn validate<const D: usize, R: Row<D>>(
        &self,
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
        Ok(())
    }
}

#[test]
fn unchanged_order_reads_each_current_id_once() {
    use std::cell::Cell;

    let mut order = ConnectionOrder::bounded(4).unwrap();
    order.prepare(4).unwrap();
    let ids = [30, 10, 40, 20];
    assert_eq!(order.order_by(|i| ids[i]), None);
    order.prepare(4).unwrap();
    let reads = Cell::new(0);
    let duplicate = order.order_by(|i| {
        reads.set(reads.get() + 1);
        ids[i]
    });
    assert_eq!(duplicate, None);
    assert_eq!(reads.get(), ids.len());
    assert_eq!(order.rows, [1, 3, 0, 2]);
}
