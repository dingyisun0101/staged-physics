//! Deterministic geometric contact and persistent spring slots. Both
//! providers resolve the weighted endpoint with this same exact selector.
use crate::{
    Connection, ConnectionBoundary, ConnectionCapacity, ConnectionEvent, ConnectionId,
    ConnectionImage, ConnectionImpulses, ConnectionOrder, Error, FormationCandidate, FormationRule,
    LinearSpring, OrderedConnections, PairImpulse, RadialInteraction, Result, SelectionError,
    math::{Pair, PairMode, law::Term},
    selection::{reserved, table, total},
};

/// A radial interaction plus persistent nearest-image springs. Each ranked
/// slot can hold one lifetime. Repeated pairs represent distinct slots.
/// A state field stores one u64 ID per slot (zero if absent), followed by
/// the last issued ID, including retired lifetimes.
pub struct SpringNetwork<const D: usize, N = f64> {
    pub(super) radial: RadialInteraction<D, N>,
    pub(super) spring: LinearSpring,
    slots: Vec<Pair>,
    limits: Vec<u64>,
    rule: FormationRule,
    form: f64,
    release: f64,
    formation: PairImpulse<D>,
    breakage: PairImpulse<D>,
}

impl<const D: usize, N: Term<f64, Value = f64>> SpringNetwork<D, N> {
    /// Set the inclusive formation radius and the largest surviving distance.
    /// Slot order breaks ties. Incident capacity is indexed by logical particle.
    pub fn new(
        radial: RadialInteraction<D, N>,
        spring: LinearSpring,
        radii: [f64; 2],
        rule: FormationRule,
        slots: Vec<Pair>,
        limits: Vec<u64>,
    ) -> Result<Self> {
        let [form, release] = radii;
        if !radii.iter().all(|r| r.is_finite() && *r >= 0.)
            || slots.is_empty()
            || slots
                .iter()
                .any(|p| p.mode() != PairMode::Unordered || p.endpoints()[1] >= limits.len())
        {
            return Err(Error::Kernel("invalid spring network"));
        }
        Ok(Self {
            radial,
            spring,
            slots,
            limits,
            rule,
            form,
            release,
            formation: PairImpulse::NONE,
            breakage: PairImpulse::NONE,
        })
    }

    /// Apply fixed endpoint momentum changes to accepted events, after selection.
    pub fn with_impulses(
        mut self,
        formation: PairImpulse<D>,
        breakage: PairImpulse<D>,
    ) -> Result<Self> {
        if [formation, breakage]
            .iter()
            .any(|j| j.first.iter().chain(&j.second).any(|v| !v.0.is_finite()))
        {
            return Err(Error::Kernel("invalid event impulse"));
        }
        self.formation = formation;
        self.breakage = breakage;
        Ok(self)
    }

    /// Number of entries in the lifetime field, including the issue counter.
    pub fn state_len(&self) -> usize {
        self.slots.len() + 1
    }
    pub(super) fn count(&self) -> usize {
        self.limits.len()
    }
}

// Fixed-size numerical tables are reserved before the first step.
pub(super) fn buffer<T: Clone>(n: usize, value: T) -> Result<Vec<T>> {
    let mut v = reserved(n).map_err(|_| Error::AllocationFailed)?;
    v.resize(n, value);
    Ok(v)
}

/// Validate input IDs and capacity before using any force. The row order
/// is independent of priority, which applies only to new events.
pub(super) struct Active<const D: usize> {
    rows: Vec<Connection<D>>,
    order: ConnectionOrder,
    counts: Vec<u64>,
}
impl<const D: usize> Active<D> {
    pub(super) fn bytes(n: usize, k: usize) -> Result<usize> {
        total(&[
            table::<Connection<D>>(k).map_err(|_| Error::SizeOverflow)?,
            ConnectionOrder::storage_bytes(k).map_err(|_| Error::SizeOverflow)?,
            table::<u64>(n).map_err(|_| Error::SizeOverflow)?,
        ])
        .map_err(|_| Error::SizeOverflow)
    }
    pub(super) fn new(n: usize, k: usize) -> Result<Self> {
        Ok(Self {
            rows: reserved(k).map_err(|_| Error::AllocationFailed)?,
            order: ConnectionOrder::bounded(k).map_err(|_| Error::AllocationFailed)?,
            counts: buffer(n, 0)?,
        })
    }
    pub(super) fn ordered<N>(
        &mut self,
        net: &SpringNetwork<D, N>,
        ids: &[u64],
    ) -> Result<OrderedConnections<'_, D>> {
        rows(&net.slots, ids, &mut self.rows)?;
        ConnectionCapacity::Incident(&net.limits)
            .check(self.rows.iter().map(|r| r.pair()), &mut self.counts)
            .map_err(|_| Error::Kernel("invalid live capacity"))?;
        self.order
            .by_id(&self.rows)
            .map_err(|_| Error::Kernel("invalid connection IDs"))
    }
}

fn rows<const D: usize>(slots: &[Pair], ids: &[u64], out: &mut Vec<Connection<D>>) -> Result<()> {
    let issued = ids[slots.len()];
    out.clear();
    for (&pair, &id) in slots.iter().zip(ids) {
        if id > issued {
            return Err(Error::Kernel("unissued connection ID"));
        }
        if id != 0 {
            out.push(Connection::new(
                ConnectionId(id),
                pair,
                ConnectionImage::Nearest,
            ));
        }
    }
    Ok(())
}

/// One exact maximum-cardinality or priority solve at each weighted endpoint.
pub(super) struct Events<const D: usize> {
    rows: Vec<Connection<D>>,
    candidates: Vec<FormationCandidate>,
    solver: ConnectionBoundary,
    impulses: ConnectionImpulses<D>,
}
impl<const D: usize> Events<D> {
    pub(super) fn bytes<N>(net: &SpringNetwork<D, N>) -> Result<usize> {
        let (n, k) = (net.limits.len(), net.slots.len());
        let layout = || -> std::result::Result<_, SelectionError> {
            total(&[
                table::<Connection<D>>(k)?,
                table::<FormationCandidate>(k)?,
                ConnectionBoundary::storage_bytes(net.rule, n, k, k)?,
                ConnectionImpulses::<D>::storage_bytes(n)
                    .map_err(|_| SelectionError::AllocationFailed)?,
            ])
        };
        layout().map_err(|_| Error::SizeOverflow)
    }
    pub(super) fn new<N>(net: &SpringNetwork<D, N>) -> Result<Self> {
        let (n, k) = (net.limits.len(), net.slots.len());
        Ok(Self {
            rows: reserved(k).map_err(|_| Error::AllocationFailed)?,
            candidates: reserved(k).map_err(|_| Error::AllocationFailed)?,
            solver: ConnectionBoundary::bounded(net.rule, n, k, k)
                .map_err(|_| Error::AllocationFailed)?,
            impulses: ConnectionImpulses::new(n).map_err(|_| Error::AllocationFailed)?,
        })
    }

    /// Output IDs remain private until the velocity change also succeeds.
    /// An overflowing open-space distance exceeds every finite cutoff.
    pub(super) fn resolve<N>(
        &mut self,
        net: &SpringNetwork<D, N>,
        points: &[[f64; D]],
        old: &[u64],
        next: &mut [u64],
    ) -> Result<&[[f64; D]]> {
        rows(&net.slots, old, &mut self.rows)?;
        let distance = |pair: Pair| {
            let [a, b] = pair.endpoints();
            net.radial
                .space
                .distance(points[a], points[b])
                .unwrap_or(f64::INFINITY)
        };
        self.candidates.clear();
        for (i, &pair) in net.slots.iter().enumerate() {
            if old[i] == 0 && distance(pair) <= net.form {
                self.candidates.push(FormationCandidate {
                    pair,
                    priority: 0,
                    key: u64::try_from(i).map_err(|_| Error::SizeOverflow)?,
                });
            }
        }
        let changes = self
            .solver
            .resolve(
                net.rule,
                &[ConnectionCapacity::Incident(&net.limits)],
                &self.rows,
                &self.candidates,
                |row| distance(row.pair()) > net.release,
                |_| true,
            )
            .map_err(|_| Error::Kernel("connection selection"))?;
        next.copy_from_slice(old);
        let k = net.slots.len();
        for id in &mut next[..k] {
            if *id != 0
                && changes
                    .breakages()
                    .binary_search(&ConnectionId(*id))
                    .is_ok()
            {
                *id = 0;
            }
        }
        for hit in changes.formations() {
            next[k] = next[k]
                .checked_add(1)
                .ok_or(Error::Kernel("ID exhaustion"))?;
            next[usize::try_from(hit.key).map_err(|_| Error::SizeOverflow)?] = next[k];
        }
        self.impulses
            .momentum(&changes, |event| {
                Ok(match event {
                    ConnectionEvent::Breakage { .. } => net.breakage,
                    ConnectionEvent::Formation(_) => net.formation,
                })
            })
            .map_err(|_| Error::Kernel("invalid connection impulse"))
    }
}
