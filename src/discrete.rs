//! Ordered categorical sweeps and synchronous threshold dynamics on the host.
use crate::{
    Error, Result,
    compute::{Element, Field, Inputs, Measurement, Partitions, ReadSet, Transition, Workspace},
    math::discrete::{LabelChange, label_counts, replace_label},
};
use num_traits::{Float, PrimInt};
use std::sync::Arc;

pub use crate::math::discrete::{NeighborGraph, Reduction};

/// A fixed graph with run-specific thresholds and synchronous Boolean state.
pub struct ThresholdDynamics<F: Element> {
    graph: Arc<NeighborGraph<F>>,
    mode: Reduction,
    active: Field<bool>,
    influence: Field<F>,
    thresholds: Field<F>,
}
impl<F: Element + Float> ThresholdDynamics<F> {
    /// Declare the node fields once. The graph is shared by prepared runs.
    pub fn resolve(
        fields: crate::compute::Binding<F>,
        graph: NeighborGraph<F>,
        mode: Reduction,
    ) -> Result<Self> {
        let n = graph.nodes();
        Ok(Self {
            graph: Arc::new(graph),
            mode,
            active: fields.field(crate::compute::Flag, [n])?,
            influence: fields.real([n])?,
            thresholds: fields.real([n])?,
        })
    }

    /// Bind initial state and derive its influence in the same order as subsequent steps.
    pub fn inputs(&self, active: Vec<bool>, thresholds: Vec<F>) -> Result<Inputs> {
        if thresholds.len() != self.graph.nodes() || active.len() != self.graph.nodes() {
            return Err(Error::LengthMismatch);
        }
        if thresholds.iter().any(|x| !x.is_finite()) {
            return Err(Error::Kernel("nonfinite threshold"));
        }
        let mut influence = vec![F::zero(); active.len()];
        self.graph
            .reduce(&active, self.mode, &mut influence)
            .map_err(|e| Error::Kernel(e.0))?;
        let mut inputs = Inputs::new();
        inputs.bind(&self.active, active)?;
        inputs.bind(&self.influence, influence)?;
        inputs.bind(&self.thresholds, thresholds)?;
        Ok(inputs)
    }

    /// All nodes compare their previous influence strictly to their threshold.
    /// Then refresh the influence of the new state before publishing either field.
    pub fn transition(&mut self) -> Result<Transition> {
        let graph = Arc::clone(&self.graph);
        let mode = self.mode;
        self.active.manifest().simultaneous(
            (&mut self.active, &mut self.influence),
            |(mut a, mut y)| {
                a.overwrite_pair_with(
                    &mut y,
                    "threshold dynamics",
                    &self.thresholds,
                    move |(_, previous), threshold, (active, out), _| {
                        for i in 0..active.len() {
                            active[i] = previous[i] > threshold[i];
                        }
                        graph
                            .reduce(active, mode, out)
                            .map_err(|e| Error::Kernel(e.0))
                    },
                )
            },
        )
    }
    /// Node state in graph order.
    pub fn active(&self) -> &Field<bool> {
        &self.active
    }
    /// Influence for the same published state.
    pub fn influence(&self) -> &Field<F> {
        &self.influence
    }
    /// Fixed threshold for each node.
    pub fn thresholds(&self) -> &Field<F> {
        &self.thresholds
    }
}

/// One ordered sweep. Every accepted replacement is visible to the next event.
pub struct Population<'a, L, C> {
    labels: &'a mut [L],
    counts: &'a mut [C],
    changes: C,
}
impl<L: PrimInt, C: PrimInt> Population<'_, L, C> {
    /// Current labels in flat site order.
    pub fn labels(&self) -> &[L] {
        self.labels
    }
    /// Exact populations in category order.
    pub fn counts(&self) -> &[C] {
        self.counts
    }
    /// Number of effective replacements so far, including repeat visits to a site.
    pub fn changes(&self) -> C {
        self.changes
    }
    /// Change one label and its two counts atomically. Assigning the current label
    /// returns `None` without incrementing the replacement counter.
    pub fn replace(&mut self, site: usize, label: L) -> Result<Option<LabelChange<L>>> {
        let old = self
            .labels
            .get_mut(site)
            .ok_or(Error::Kernel("site out of range"))?;
        if *old == label {
            return Ok(None);
        }
        let changes = self
            .changes
            .checked_add(&C::one())
            .ok_or(Error::Kernel("replacement count overflow"))?;
        let result = replace_label(old, label, self.counts)
            .map_err(|_| Error::Kernel("invalid categorical replacement"))?;
        self.changes = changes;
        Ok(result)
    }
}

/// Site labels, an exact conserved histogram, a per-sweep event count and a logical clock.
/// Labels and population counts may have different integer widths.
pub struct CategoricalState<L: Element, C: Element> {
    labels: Field<L>,
    totals: Field<C>,
    categories: usize,
    clock: Field<u64>,
}
impl<L: Element + PrimInt, C: Element + PrimInt> CategoricalState<L, C> {
    /// Declare a nonempty lattice. Every category must fit L and the whole population must fit C.
    pub fn resolve(
        manifest: crate::compute::Manifest,
        shape: impl Into<Box<[usize]>>,
        categories: usize,
    ) -> Result<Self> {
        let labels = manifest.field(Exact::<L>(std::marker::PhantomData), shape)?;
        let n: usize = labels.shape().iter().product();
        if n == 0 || categories == 0 || L::from(categories - 1).is_none() || C::from(n).is_none() {
            return Err(Error::Kernel("invalid population shape or integer width"));
        }
        Ok(Self {
            labels,
            totals: manifest.field(
                Exact::<C>(std::marker::PhantomData),
                [categories.checked_add(1).ok_or(Error::SizeOverflow)?],
            )?,
            categories,
            clock: manifest.field(crate::compute::Counter, [])?,
        })
    }

    /// Derive counts from validated labels. The first event sees `sweep`.
    pub fn inputs(&self, labels: Vec<L>, sweep: u64) -> Result<Inputs> {
        if labels.len() != self.labels.shape().iter().product::<usize>() {
            return Err(Error::LengthMismatch);
        }
        let mut totals = label_counts::<L, C>(&labels, self.categories)
            .map_err(|_| Error::Kernel("invalid initial population"))?;
        totals.push(C::zero());
        let mut inputs = Inputs::new();
        inputs.bind_shaped(&self.labels, self.labels.shape(), labels)?;
        inputs.bind(&self.totals, totals)?;
        inputs.bind_shaped(&self.clock, [], [sweep])?;
        Ok(inputs)
    }
    /// Site field preserving its original shape.
    pub fn labels(&self) -> &Field<L> {
        &self.labels
    }
    /// Logical index of the next sweep.
    pub fn clock(&self) -> &Field<u64> {
        &self.clock
    }
    /// Exact category counts in ordinal order.
    pub fn counts(&self) -> Result<Measurement<Vec<C>>> {
        self.labels.manifest().array(
            "population counts",
            &self.totals,
            self.categories,
            |totals, out| {
                out.copy_from_slice(&totals[..out.len()]);
                Ok(())
            },
        )
    }
    /// Effective replacements in the last committed sweep. Initially zero.
    pub fn changes(&self) -> Measurement<C> {
        let n = self.categories;
        self.labels
            .manifest()
            .measure("replacements", &self.totals, move |totals| Ok(totals[n]))
    }
    /// Declare one sweep with no auxiliary reads or scratch.
    pub fn transition(
        &mut self,
        apply: impl Fn(&mut Population<'_, L, C>, u64) -> Result<()> + Send + Sync + 'static,
    ) -> Result<Transition> {
        self.transition_with(
            (),
            Workspace::new(0, || Ok(())),
            move |p, sweep, (), _, _| apply(p, sweep),
        )
    }
    /// Declare one sweep with read-only inputs and private scratch. Reinitialize derived
    /// scratch from the published state on every call, including after retries and restores.
    pub fn transition_with<R: ReadSet, W: Send + 'static>(
        &mut self,
        reads: R,
        workspace: Workspace<W>,
        apply: impl for<'a> Fn(
            &mut Population<'_, L, C>,
            u64,
            R::Slices<'a>,
            &Partitions,
            &mut W,
        ) -> Result<()>
        + Send
        + Sync
        + 'static,
    ) -> Result<Transition> {
        let n = self.categories;
        self.labels.manifest().simultaneous(
            (&mut self.labels, &mut self.totals, &mut self.clock),
            |(mut a, mut b, mut t)| {
                t.update("advance sweep", |old, out| {
                    out[0] = old[0]
                        .checked_add(1)
                        .ok_or(Error::Kernel("sweep overflow"))?;
                    Ok(())
                })?;
                a.overwrite_pair_with_workspace(
                    &mut b,
                    "ordered categorical events",
                    (t.read(), reads),
                    workspace,
                    move |(old, totals), (clock, r), (labels, output), pool, scratch| {
                        labels.copy_from_slice(old);
                        let (counts, changes) = output.split_at_mut(n);
                        counts.copy_from_slice(&totals[..n]);
                        let mut pop = Population {
                            labels,
                            counts,
                            changes: C::zero(),
                        };
                        apply(&mut pop, clock[0], r, pool, scratch)?;
                        changes[0] = pop.changes;
                        Ok(())
                    },
                )
            },
        )
    }
}

struct Exact<T>(std::marker::PhantomData<T>);
impl<T: Element + PrimInt> crate::compute::StorageDomain for Exact<T> {
    type Value = T;
    fn precision(&self) -> Option<crate::compute::Precision> {
        None
    }
}
