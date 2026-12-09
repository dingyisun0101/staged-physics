//! Ordered events keep integer labels and independently sized conserved populations.
use staged_physics::prelude::*;
fn main() -> Result<()> {
    let categories = Axis::with_labels(["species_a", "species_b"])?;
    let mut population = CategoricalState::declare([Axis::with_length(3)?], categories.clone())?;
    population.labels_mut().with_initializer(vec![0_u8, 1, 1])?;
    population.counts_mut().with_initializer(vec![1_u8, 2])?;
    let events = Axis::with_length(2)?.with_name("event")?;
    let mut pairs = Tensor::declare([events.clone(), Axis::with_length(2)?])?
        .with_integer_bounds(IntegerBounds::inclusive(0_u8..=2)?)?;
    pairs.with_initializer(vec![0_u8, 1, 1, 2])?;
    let mut probabilities = Matrix::declare(
        categories.with_name("source_category")?,
        categories.with_name("target_category")?,
    )?;
    probabilities.with_initializer(real!([[0, 1], [1, 0]]))?;
    let mut draws = Tensor::declare([events])?;
    draws.with_initializer(real!([0.25, 0.25]))?;
    let mut program = UpdatePlan::ordered((OrderedReplacement::declare().apply(
        &mut population,
        &pairs,
        &probabilities,
        &draws,
    )?,));
    program.materialize(&ExecutionContext::cpu()?)?;
    program.execute()?;
    assert_eq!(
        population.counts().observe()?.native_values::<u8>()?,
        &[3, 0]
    );
    Ok(())
}
