# Discrete state on a host

Enable the `discrete` feature for both models. Use the same `Program`,
`ExecutionContext` and `Run` as a chain or particle simulation. For a Workflow
simulation, prepare with its granted execution context. Each instance owns
its fields and scratch. The two transitions below execute on the CPU.

## Ordered replacements

Declare `CategoricalState::<u8, u32>::resolve(manifest, [rows, columns], categories)`
for byte labels and 32-bit counts. Category and site ordinals start at zero.
The largest category index must fit the label type. The whole lattice and
the number of effective replacements in any sweep must fit the count type.
Use `inputs(labels, first_sweep)` to construct the conserved histogram once.

The closure sees the sweep index before increment. Every call to
`population.replace(site, category)` changes the label and counts together.
The next event reads those changes. Repeated assignments to the same value
do nothing. Changing a site and changing it back counts twice. A failed
sweep leaves the previous labels, histogram, replacement count and clock
available to observers.

For a dynamic coefficient field and a derived sampling index, use
`transition_with` and a charged `Workspace`. Rebuild the index from
`population.counts()` at the start of each sweep and apply the same transfers
after each accepted replacement. This also handles retries and checkpoint
restores. Identify random events by the sweep, event ordinal and stream.
Pair geometry, probabilities and termination criteria belong to the model.

## Synchronous thresholds

Construct a `NeighborGraph` from zero-based undirected edges in the required
summation order. `ThresholdDynamics::inputs` computes the initial influence.
Each step sets each node to `previous_influence > threshold`. Equality gives
false. The next influence uses all newly set nodes. Both fields publish in
one step. Choose `Reduction::Sum` for a raw weighted sum or
`Reduction::DegreeMean` for a sum divided by the full incident degree.
An isolated node receives zero. Keep the same graph and bind a fresh input
for each replicate. A different graph needs a new declaration.

Run the [example](../examples/discrete.rs) with
`cargo run --locked --example discrete --features discrete`. The
[tests](../tests/discrete.rs) include two-cycles, overflow, rollback,
repeated replacements and checkpoint replay.
