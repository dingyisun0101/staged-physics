# Layered API review in progress

Review started from `54def49` and follows the implemented public API. Examples
combine related operations, proceed layer by layer and wait for the user's
comments. This document records feedback and findings; it does not authorize or
claim implementation changes. Collect the remaining comments before the final
design discussion. See [architecture](ARCHITECTURE.md) and
[the ergonomics contract](ERGONOMICS.md) for the current layering and effects.

## Progress

| Layer | Conversational review status |
| --- | --- |
| State | Particle roles, physical clock and late batch initialization accepted |
| Laws | Standalone spring and shared power-law grammar accepted |
| Interactions | Springs/boundaries, breaking/healing, categorical replacement and strict graph thresholds accepted |
| Evolution | Ordered integration/clock and Langevin continuation accepted |
| Observables | Kinetic measurement example being presented; exact Ising energy remains |
| Composed models | Pending |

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

## Next presentation

Standalone kinetic energy and kinetic thermal-energy estimation, sharing a
same-start particle state and separate result destinations. Then review exact
integral Ising energy, followed by composed models and the collected findings.

No numerical producer, performance campaign or runtime implementation change is
part of this conversational review.
