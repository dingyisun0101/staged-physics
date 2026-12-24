// Broadcast reaches the entire pool. Each participating thread takes a
// distinct producer once. No lock is held while a region callback runs.
fn distribute<P, F, E>(mut source: P, mut len: usize, group: usize, work: &F) -> Result<(), E>
where
    P: Producer,
    F: Fn(P::Item) -> Result<(), E> + Sync,
    E: Send,
{
    use std::sync::Mutex;
    let mut slots = Vec::with_capacity(len.div_ceil(group));
    while len > group {
        let (part, tail) = source.split_at(group);
        slots.push(Mutex::new(Some(part)));
        source = tail;
        len -= group;
    }
    slots.push(Mutex::new(Some(source)));
    let caller = rayon::current_thread_index().expect("inside the plan pool");
    let failures = rayon::broadcast(|thread| {
        let index = (thread.index() + thread.num_threads() - caller) % thread.num_threads();
        let slot = slots.get(index)?;
        let part = slot.lock().unwrap().take().expect("one owner per group");
        part.into_iter()
            .try_for_each(work)
            .err()
            .map(|e| (index, e))
    });
    failures
        .into_iter()
        .flatten()
        .min_by_key(|(index, _)| *index)
        .map_or(Ok(()), |(_, error)| Err(error))
}
