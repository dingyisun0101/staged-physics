//! Wall-clock intervals from one outer executor and its joined region callbacks.
//! Only the private tracing build links this module. Each process runs one model.
use std::{
    sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
    time::Instant,
};

const PASSES: usize = 512;
const REGIONS: usize = 8;

/// Keep independent writers on separate cache lines. Save both stamps after
/// the gather so that publication stays outside its observed interval.
#[repr(align(128))]
struct Interval(AtomicU64, AtomicU64);

struct Record {
    intervals: [Interval; REGIONS],
    joined: AtomicU64,
}

static RECORDS: [Record; PASSES] = [const {
    Record {
        intervals: [const { Interval(AtomicU64::new(0), AtomicU64::new(0)) }; REGIONS],
        joined: AtomicU64::new(0),
    }
}; PASSES];
static INDEX: AtomicUsize = AtomicUsize::new(0);
static WIDTH: AtomicUsize = AtomicUsize::new(0);
static COUNT: AtomicUsize = AtomicUsize::new(0);

/// Touch all trace pages before starting the process timers.
pub fn prepare() {
    for record in &RECORDS {
        for slot in &record.intervals {
            slot.0.store(0, Relaxed);
            slot.1.store(0, Relaxed);
        }
        record.joined.store(0, Relaxed);
    }
}

/// One parallel iterator invocation. The caller records the return after join.
pub struct Pass {
    record: &'static Record,
    start: Instant,
}

impl Pass {
    /// The model uses one constant partition shape for all RK4 evaluations.
    pub fn start(rows: usize, size: usize, workers: usize) -> Self {
        let record = &RECORDS[INDEX.fetch_add(1, Relaxed)];
        let regions = rows.div_ceil(size);
        assert!((1..=REGIONS).contains(&regions));
        WIDTH.store(workers, Relaxed);
        COUNT.store(regions, Relaxed);
        Self {
            record,
            start: Instant::now(),
        }
    }

    fn stamp(&self) -> u64 {
        u64::try_from(self.start.elapsed().as_nanos()).expect("bounded force pass")
    }

    /// The guard ends when the callback is about to return.
    pub fn enter(&self, index: usize) -> Region<'_> {
        Region(self, index, self.stamp())
    }

    /// Called immediately after the iterator returns on the outer thread.
    pub fn finish(self) {
        self.record.joined.store(self.stamp(), Relaxed);
    }
}

/// Each callback owns a distinct slot for this pass.
pub struct Region<'a>(&'a Pass, usize, u64);

impl Drop for Region<'_> {
    fn drop(&mut self) {
        let end = self.0.stamp();
        let slot = &self.0.record.intervals[self.1];
        slot.0.store(self.2, Relaxed);
        slot.1.store(end, Relaxed);
    }
}

/// Return nanoseconds with all selected workers inside callbacks. Durations
/// count overlapping wall intervals, including any preemption inside a callback.
fn overlap(events: &mut [(u64, bool)], width: usize) -> u64 {
    events.sort_unstable();
    let mut active = 0;
    let mut previous = 0;
    let mut total = 0;
    for &(stamp, entering) in events.iter() {
        if active == width {
            total += stamp - previous;
        }
        if entering {
            active += 1;
        } else {
            active -= 1;
        }
        assert!(active <= width);
        previous = stamp;
    }
    assert_eq!(active, 0);
    total
}

/// Aggregate after timing. Include every pass and reject malformed intervals.
pub fn report() {
    let count = COUNT.load(Relaxed);
    let width = WIDTH.load(Relaxed);
    assert_eq!(INDEX.load(Relaxed), PASSES);
    let mut totals = [0_u64; 7];
    for record in &RECORDS {
        let joined = record.joined.load(Relaxed);
        let mut first = joined;
        let (mut last, mut latest_start, mut longest, mut work) = (0, 0, 0, 0);
        let mut events = [(0, false); 2 * REGIONS];
        for (i, slot) in record.intervals.iter().enumerate() {
            let start = slot.0.load(Relaxed);
            let end = slot.1.load(Relaxed);
            if i >= count {
                assert_eq!((start, end), (0, 0));
                continue;
            }
            assert!(start < end && end <= joined);
            first = first.min(start);
            last = last.max(end);
            latest_start = latest_start.max(start);
            longest = longest.max(end - start);
            work += end - start;
            events[2 * i] = (start, true);
            events[2 * i + 1] = (end, false);
        }
        let full = overlap(&mut events[..2 * count], width);
        let values = [
            first,
            last - first,
            joined - last,
            work,
            longest,
            latest_start - first,
            full,
        ];
        for (total, part) in totals.iter_mut().zip(values) {
            *total += part;
        }
    }
    println!("trace {PASSES} {width} {count} {totals:?}");
}

#[cfg(test)]
mod tests {
    use super::overlap;

    #[test]
    fn ties_and_staggered_regions() {
        let mut events = [
            (7, false),
            (3, true),
            (1, true),
            (5, false),
            (5, true),
            (9, false),
        ];
        assert_eq!(overlap(&mut events, 2), 4);
        assert_eq!(overlap(&mut events, 3), 0);
    }
}
