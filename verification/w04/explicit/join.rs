// Split only at the original fold boundaries. Keep the leftmost error
// independently of the order in which the two branches complete.
fn distribute<P, F, E>(source: P, len: usize, group: usize, work: &F) -> Result<(), E>
where
    P: Producer,
    F: Fn(P::Item) -> Result<(), E> + Sync,
    E: Send,
{
    if len <= group {
        return source.into_iter().try_for_each(work);
    }
    let split = len.div_ceil(group).div_ceil(2) * group;
    let (left, right) = source.split_at(split);
    let (first, second) = rayon::join(
        || distribute(left, split, group, work),
        || distribute(right, len - split, group, work),
    );
    first.and(second)
}
