//! Replay saved downstream state trajectories, without linking or running old Fandong.
#![cfg(all(feature = "cpu", feature = "networks"))]
use staged_physics::prelude::*;

#[test]
fn archived_fandong_trajectories_match_in_both_precisions() -> Result<()> {
    macro_rules! check {
        ($native:ty,$fixture:literal) => {{
            for (case, amplitude) in [0.3 as $native, 0.7 as $native, 0.9 as $native]
                .into_iter()
                .enumerate()
            {
                let nodes = Axis::with_length(81)?.with_name("node")?;
                let mut edges = Vec::new();
                for row in 0..9 {
                    for column in 0..9 {
                        let node = row * 9 + column;
                        if column + 1 < 9 {
                            edges.push([node as i32 + 1, node as i32 + 2]);
                        }
                        if row + 1 < 9 {
                            edges.push([node as i32 + 1, node as i32 + 10]);
                        }
                    }
                }
                let edge_count = edges.len();
                let mut graph = NeighborGraph::declare(nodes.clone(), edges)?
                    .with_representation::<$native>()?;
                graph.with_initializer(vec![amplitude; edge_count])?;
                let mut active = Tensor::declare([nodes.clone()])?;
                active.with_initializer((0..81).map(|i| i % 3 == 0).collect::<Vec<_>>())?;
                let mut thresholds = Tensor::declare([nodes])?;
                thresholds.with_initializer(
                    (0..81)
                        .map(|i| (i % 7) as $native / 9 as $native)
                        .collect::<Vec<_>>(),
                )?;
                let program =
                    UpdatePlan::ordered((network_transition(&graph, &thresholds, &mut active)?,));
                let mut run = program.prepare(&ExecutionContext::cpu()?)?.instantiate()?;
                for line in include_str!($fixture).lines() {
                    let mut parts = line.split_whitespace();
                    let fixture_case: usize =
                        parts.next().expect("case").parse().expect("case integer");
                    if fixture_case != case {
                        continue;
                    }
                    let step = parts.next().expect("step");
                    let expected = parts.next().expect("states");
                    let actual: String = run
                        .observe(&active)?
                        .native_values::<bool>()?
                        .iter()
                        .map(|&value| if value { '1' } else { '0' })
                        .collect();
                    assert_eq!(
                        actual,
                        expected,
                        "{} case {case} step {step}",
                        stringify!($native)
                    );
                    run.execute()?;
                }
            }
        }};
    }
    check!(f32, "fixtures/fandong-f32.tsv");
    check!(f64, "fixtures/fandong-f64.tsv");
    Ok(())
}
