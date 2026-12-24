//! Private W04 experiment, compiled only inside an isolated compute snapshot.
use rayon::iter::{
    IndexedParallelIterator,
    plumbing::{Producer, ProducerCallback},
};

struct Dispatch<F> {
    len: usize,
    group: usize,
    work: F,
}

pub(crate) fn dispatch<I, F, E>(regions: I, workers: usize, work: F) -> Result<(), E>
where
    I: IndexedParallelIterator,
    F: Fn(I::Item) -> Result<(), E> + Sync,
    E: Send,
{
    let len = regions.len();
    regions.with_producer(Dispatch {
        len,
        group: len.div_ceil(workers),
        work,
    })
}

impl<Item, F, E> ProducerCallback<Item> for Dispatch<F>
where
    F: Fn(Item) -> Result<(), E> + Sync,
    E: Send,
{
    type Output = Result<(), E>;

    fn callback<P: Producer<Item = Item>>(self, producer: P) -> Self::Output {
        distribute(producer, self.len, self.group, &self.work)
    }
}
