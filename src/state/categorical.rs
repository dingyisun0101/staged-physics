//! Categorical physical state retains compact labels and independently wider counts.
use staged_math::{
    Result,
    domain::{Axis, Integer},
    scalar::IntegerBounds,
    tensor::{Tensor, Vector},
};
/// A fixed site domain and category domain with exact conserved population.
/// Stored native labels are zero-based category ordinals; public category axes retain
/// mathematical labels. Physical transitions validate the entire count/label invariant.
pub struct CategoricalState {
    sites: Vec<Axis>,
    categories: Axis,
    labels: Tensor,
    counts: Vector,
}
impl CategoricalState {
    /// Declares state with lifetime bounds derived from fixed site/category cardinalities.
    pub fn declare(sites: impl IntoIterator<Item = Axis>, categories: Axis) -> Result<Self> {
        if categories.is_empty() {
            return Err(crate::native::domain_error(
                "categorical state requires a nonempty category domain",
            ));
        }
        let sites: Vec<_> = sites.into_iter().collect();
        let population = sites
            .iter()
            .try_fold(1_usize, |n, a| n.checked_mul(a.len()))
            .ok_or_else(|| {
                crate::native::domain_error("site cardinality exceeds addressable state")
            })?;
        Ok(Self {
            sites: sites.clone(),
            categories: categories.clone(),
            labels: Tensor::declare(sites)?
                .with_domain::<Integer>()?
                .with_integer_bounds(IntegerBounds::inclusive(
                    0_u128..=(categories.len() - 1) as u128,
                )?)?,
            counts: Vector::declare(categories)?
                .with_domain::<Integer>()?
                .with_integer_bounds(IntegerBounds::inclusive(0_u128..=population as u128)?)?,
        })
    }
    /// Checks explicit edits against the original immutable physical signature.
    pub(crate) fn validate_schema(&self) -> Result<()> {
        crate::native::same_axes(&self.sites, self.labels.axes())?;
        crate::native::same_axes(std::slice::from_ref(&self.categories), self.counts.axes())
    }
    /// Exact category ordinals on the declared site axes.
    pub fn labels(&self) -> &Tensor {
        &self.labels
    }
    /// Initialization or explicit mathematical editing; transitions revalidate consistency.
    pub fn labels_mut(&mut self) -> &mut Tensor {
        &mut self.labels
    }
    /// Exact populations in category-axis order, including absent categories.
    pub fn counts(&self) -> &Vector {
        &self.counts
    }
    /// Initialization or explicit mathematical editing; transitions revalidate consistency.
    pub fn counts_mut(&mut self) -> &mut Vector {
        &mut self.counts
    }
}
