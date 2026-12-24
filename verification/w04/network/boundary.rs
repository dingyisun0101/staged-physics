//! Native exact solve. The four-site layout gives each vertex one site,
//! so a changed lifetime set can be packed in linear time without sorting
//! partners at a given endpoint. CPU forces still visit increasing IDs.
use super::{CartesianSpace, PERIOD, Pair, RULE, Result, kick, slots};
use staged_physics::{
    Connection, ConnectionBoundary, ConnectionCapacity, ConnectionEvent, ConnectionId,
    ConnectionImage, ConnectionImpulses, FormationCandidate,
};

pub(super) struct Update<'a> {
    pub active: &'a [Connection<2>],
    pub momentum: &'a [[f64; 2]],
}

pub(super) struct Boundary {
    pub ids: Vec<u64>,
    pub active: Vec<Connection<2>>,
    pub counts: [usize; 6],
    space: CartesianSpace<2>,
    pairs: Vec<Pair>,
    limits: Vec<u64>,
    eligible: Vec<FormationCandidate>,
    solver: ConnectionBoundary,
    impulses: ConnectionImpulses<2>,
    diagnostic: bool,
}

impl Boundary {
    pub fn new(n: usize, diagnostic: bool) -> Result<Self> {
        let pairs = slots(n);
        let k = pairs.len();
        Ok(Self {
            ids: vec![0; k + 1],
            active: Vec::with_capacity(k),
            counts: [0; 6],
            space: CartesianSpace::periodic([PERIOD; 2])?,
            pairs,
            limits: vec![1; n],
            eligible: Vec::with_capacity(k),
            solver: ConnectionBoundary::bounded(RULE, n, k, k)?,
            impulses: ConnectionImpulses::new(n)?,
            diagnostic,
        })
    }

    /// Select using the same endpoint positions on both native strategies.
    /// A failed issuance aborts this process before any sample can be accepted.
    pub fn resolve(&mut self, x: &[[f64; 2]]) -> Result<Option<Update<'_>>> {
        let distance = |pair: Pair| {
            let [a, b] = pair.endpoints();
            self.space.distance(x[a], x[b]).unwrap_or(f64::INFINITY)
        };
        self.eligible.clear();
        for (i, &pair) in self.pairs.iter().enumerate() {
            if self.ids[i] == 0 && distance(pair) <= 0.5 {
                self.eligible.push(FormationCandidate {
                    pair,
                    key: u64::try_from(i)?,
                    priority: 0,
                });
            }
        }
        let changes = self.solver.resolve(
            RULE,
            &[ConnectionCapacity::Incident(&self.limits)],
            &self.active,
            &self.eligible,
            |link| distance(link.pair()) > 0.75,
            |_| true,
        )?;
        let formed = changes.formations().len();
        let retired = changes.breakages().len();
        if self.diagnostic {
            self.counts[0] += formed;
            self.counts[1] += retired;
            self.counts[2] += self.active.len() - retired;
            // All three edges of the same quartet proposed together.
            // No surviving edge in that quartet can reserve a site.
            self.counts[3] += self
                .eligible
                .windows(3)
                .filter(|w| w[0].key % 3 == 0 && w[2].key == w[0].key + 2)
                .count();
        }
        if formed + retired == 0 {
            return Ok(None);
        }
        self.counts[4] += 1;
        let k = self.pairs.len();
        for id in &mut self.ids[..k] {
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
            self.ids[k] = self.ids[k].checked_add(1).ok_or("lifetime exhaustion")?;
            self.ids[usize::try_from(hit.key)?] = self.ids[k];
        }
        let total = self.impulses.momentum(&changes, |event| {
            Ok(match event {
                ConnectionEvent::Formation(_) => kick(-1. / 64.),
                ConnectionEvent::Breakage { .. } => kick(1. / 64.),
            })
        })?;
        self.active.clear();
        for (&pair, &id) in self.pairs.iter().zip(&self.ids) {
            if id != 0 {
                self.active.push(Connection::new(
                    ConnectionId(id),
                    pair,
                    ConnectionImage::Nearest,
                ));
            }
        }
        if total.as_flattened().iter().any(|&j| j != 0.) {
            self.counts[5] += 1;
        }
        Ok(Some(Update {
            active: &self.active,
            momentum: total,
        }))
    }
}
