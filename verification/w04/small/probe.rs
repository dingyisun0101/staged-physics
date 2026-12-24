//! Wall-clock probes compiled into the private diagnostic snapshot only.
//! Each span runs on the outer executor thread and ends after its work joins.
use std::{
    sync::atomic::{AtomicU64, Ordering::Relaxed},
    time::Instant,
};

static NS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static CALLS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Disjoint sections of a network step, in output column order.
pub enum Phase {
    /// Construct the state and ordered live connections.
    Order,
    /// Geometric force pass including its parallel join.
    Contact,
    /// Persistent force pass in lifetime order.
    Springs,
    /// Boundary decisions and impulse publication into the candidate state.
    Boundary,
}

/// Start before the phase. Dropping the guard records the elapsed duration.
pub struct Span(Phase, Instant);

impl Span {
    /// Each guard is local to one invocation.
    pub fn start(phase: Phase) -> Self {
        Self(phase, Instant::now())
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        let elapsed = u64::try_from(self.1.elapsed().as_nanos()).expect("bounded diagnostic");
        let i = match self.0 {
            Phase::Order => 0,
            Phase::Contact => 1,
            Phase::Springs => 2,
            Phase::Boundary => 3,
        };
        NS[i].fetch_add(elapsed, Relaxed);
        CALLS[i].fetch_add(1, Relaxed);
    }
}

/// Read once after the timed batch and all worker joins.
pub fn report() {
    let counts = CALLS.each_ref().map(|v| v.load(Relaxed));
    assert_eq!(counts, [128, 512, 512, 128]);
    let totals = NS.each_ref().map(|v| v.load(Relaxed));
    println!("phases {totals:?} {counts:?}");
}
