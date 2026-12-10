# Layered API review

Review started from `54def49` and follows the implemented public API. Examples
combine related operations, proceed layer by layer and wait for the user's
comments. All six presentations have been accepted. This document records
feedback and recommendations; it does not claim runtime implementation changes.
The consolidated recommendations below are for the final design discussion.
See [architecture](ARCHITECTURE.md) and
[the ergonomics contract](ERGONOMICS.md) for the current layering and effects.

## Progress

| Layer | Conversational review status |
| --- | --- |
| State | Particle roles, physical clock and late batch initialization accepted |
| Laws | Standalone spring and shared power-law grammar accepted |
| Interactions | Springs/boundaries, breaking/healing, categorical replacement and strict graph thresholds accepted |
| Evolution | Ordered integration/clock and Langevin continuation accepted |
| Observables | Kinetic measurement and exact Ising energy accepted |
| Composed models | Current helpers and equivalent lower-layer compositions accepted |

Acceptance here means the user accepted the presentation and continued the review.
Findings below remain discussion items rather than approved implementation work.

## User comments and settled review conventions

- Review one example at a time, grouping related categories, in layer order.
- Explain the snippet and its actual deferred or immediate effects.
- Use meaningful variable names and representative compositions rather than every
  overload. Keep backend implementation types out of the examples.
- The user asked what the example's left/right axis meant. Those were particle
  element labels, not axes. The clarified example uses mathematical particle
  indices 1 and 2, with x/y/z on a separate component axis; the user accepted it.
- Continue the established composition-first design: one initialization mechanism,
  explicit representation requirements, in-place effects versus independent
  ownership, optional meaningful labels, and mathematical indexing conventions.

## Findings retained for final discussion

1. Spring endpoints and categorical event endpoints expose zero-based native
   ordinals. Mathematical graph construction accepts mathematical node labels
   directly. The current names identify the interoperability boundary, but the
   difference deserves review.
2. A disabled spring distance window still captures minimum and maximum inputs,
   requiring unused-looking initializer entries.
3. Spring breaking/healing treats separations at or below the representation's
   machine epsilon as coincident. This is a representation-dependent physical
   length cutoff; changing it would change scientific behavior and requires a
   separate decision and verification.
4. Raw categorical event endpoint tensors need an explicit integer lifetime bound,
   although the population fixes the valid site domain. Labels, counts and endpoints
   otherwise retain independent minimal widths.
5. Categorical labels and their initial count histogram are supplied separately;
   the implementation checks their consistency. Automatic histogram construction
   was not claimed in the example.
6. `linear_drag` combines resistance acceleration with independent multiplicative
   velocity damping. The name does not expose that second effect. Its ordering
   before force accumulation/integration was made explicit.
7. `IndexedRng::new` currently requires manual error conversion into physics's
   `Result`. The seed, method and named random purpose are construction metadata;
   friction, thermal energy and counter use deferred numerical initialization.
8. The model-layer `network_transition` helper is a thin graph-reduction/threshold
   composition. Assess its value when reviewing composed models.
9. Kinetic `ThermalEnergy` means `2 K / (N d)`, an equipartition estimate of k_B T.
   It includes center-of-mass motion and does not correct for additional
   constraints. Keep that scientific meaning explicit in the observable review.
10. The exact Ising example needs explicit lifetime bounds for spins, endpoints,
    couplings, fields and energy. Some bounds follow from the physical contract;
    the current observable does not infer them. The spin bound [-1, 1] is a storage
    range, not the physical set {-1, +1}; zero still errors. Energy bounds must
    cover the complete permitted parameter ranges and configurations, not merely
    the first observed value. Arithmetic uses checked i128 intermediates and
    reports values or intermediates outside that working range, even when the
    declared input/destination ABI is wider or unsigned.
11. `ParticleDynamics` stores only an Euler scheme and composes clear -> alive
    spring accumulation -> Euler -> optional boundary -> clock. `network_transition`
    composes the reviewed graph reduction and strict threshold. Both reuse lower
    algorithms and ordinary math plans/effects. The current generic names hide
    specific scientific choices. Under the composition-first principle, consider
    moving these small presets to examples or project functions, reserving public
    model abstractions for shared scientific contracts that merit them. This is
    a recommendation for final discussion, not an approved removal.

## Consolidated recommendations

The accepted foundation is one declaration/initializer grammar, deferred
representation binding, independently usable physical components, explicit
destinations, ordered/simultaneous composition and the existing mathematical
preparation/execution/observation/checkpoint lifecycle. Keep those contracts.

| Area | Recommended direction |
| --- | --- |
| Mathematical indices and bounds | Accept mathematical connectivity consistently and lower it once. Derive endpoint/spin bounds from physical domains and energy bounds from complete parameter ranges where proven; retain explicit requirements when a safe lifetime range is unknown. Never infer a lifetime bound from the initial sample alone. |
| Input composition | Remove disabled-window input boilerplate, support deriving initial category counts from labels through composition, and supply normal RNG error conversion. Preserve dynamic validation and conflict diagnostics. |
| Effect grammar | Separate resistance acceleration from ordinary mathematical velocity scaling, retaining old-velocity reads and operation order. Make the existing k_B T estimator's meaning explicit. |
| Public models | Prefer examples or project functions for the two thin presets. Expose a public model abstraction when it contributes a shared scientific definition or invariants. |
| Scientific policies | Resolve the dimensional distance cutoff and the thermal estimator's treatment of bulk motion/constraints explicitly before changing those numerical behaviors. |

These are recommendations, not a completed refactor. Representation choice must
remain once per numerical owner/run, without silent casts, per-element dtype
dispatch or backend types in the public grammar. Initialization may remain far
from declaration and arrive in a batch.

Keep mechanical API/source cleanup separate from scientific behavior changes.
Mechanical changes should retain arithmetic, event order, random coordinates and
stored within-precision expectations. A new coincidence policy or degree-of-freedom
correction changes the scientific contract; retain the historical oracle and
record new expectations separately if such a change is selected. Compiler/performance
claims require their own measured evidence rather than inference from this review.

No numerical producer, performance campaign or runtime implementation change is
part of this conversational review.
