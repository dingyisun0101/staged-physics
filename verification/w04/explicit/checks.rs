use crate::{Error, Partitions};
use std::num::NonZeroUsize;

fn exercise(workers: usize) {
    let capacity = rayon::current_num_threads();
    let parts = Partitions::pooled(workers, capacity);
    let sites = NonZeroUsize::new(3).unwrap();
    for len in [0, 1, 3, 4, 6, 8, 13, 18, 25, 60, 127] {
        let mut a = vec![0; len];
        let mut b = vec![0; len];
        parts
            .for_each_pair(&mut a, &mut b, sites, |start, left, right| {
                assert_eq!(left.len(), (len - start).min(3));
                assert_eq!(start % 3, 0);
                for (i, (x, y)) in left.iter_mut().zip(right).enumerate() {
                    *x += start + i + 1;
                    *y += 1;
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(a, (1..=len).collect::<Vec<_>>());
        assert_eq!(b, vec![1; len]);
        if len > 0 {
            assert_eq!(
                parts.for_each_pair(&mut a, &mut b[1..], sites, |_, _, _| unreachable!()),
                Err(Error::ShapeMismatch)
            );
        }
        for first in (0..len).step_by(3) {
            let result = parts.try_for_each(&mut a, sites, |start, rows| {
                assert_eq!(rows.len(), (len - start).min(3));
                if start >= first { Err(start) } else { Ok(()) }
            });
            assert_eq!(result, Err(first));
        }
        parts
            .for_each(&mut b, sites, |_, rows| {
                for v in rows {
                    *v += 1;
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(b, vec![2; len]);
    }
}

#[test]
fn narrower_plans_share_a_pool_and_preserve_offsets_and_errors() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(6)
        .build()
        .unwrap();
    std::thread::scope(|scope| {
        for width in 2..=5 {
            let pool = &pool;
            scope.spawn(move || pool.install(|| exercise(width)));
        }
    });
}
