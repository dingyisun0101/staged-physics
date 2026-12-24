#[test]
fn targeted_groups_have_distinct_owners_starting_with_the_caller() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    pool.install(|| {
        let caller = rayon::current_thread_index().unwrap();
        for workers in 2..=3 {
            for len in 2_usize..=31 {
                let mut owners = vec![usize::MAX; len];
                let group = len.div_ceil(workers);
                crate::Partitions::pooled(workers, 4)
                    .for_each(&mut owners, std::num::NonZeroUsize::MIN, |_, row| {
                        row[0] = rayon::current_thread_index().unwrap();
                        Ok(())
                    })
                    .unwrap();
                for (index, &owner) in owners.iter().enumerate() {
                    assert_eq!(owner, (caller + index / group) % 4);
                }
            }
        }
    });
}
