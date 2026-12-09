# Ergonomics contract and review rounds

Apply the mathematical stack’s composition rule at the physics boundary. A new
convenience method needs evidence that existing public components cannot express
the operation clearly. Do not add parallel entry points, initializer setters,
representation setters, model-specific shortcuts, or legacy aliases.

| Action | Effect on receiver | Return |
| --- | --- | --- |
| `declare` | Creates a distinct declaration | New object or validation error |
| `with_initializer` | Attaches a recipe to the existing declaration | Success or validation error |
| `with_representation` | Refines an unbound declaration’s contract | Refined declaration or validation error |
| Physical interaction/evolution method | Captures a deferred numerical effect; does not advance values | `Update` or validation error |
| `write_result_to` | Selects the explicit destination of a deferred calculation | Update, or distinct definition for `NewObject` |
| `materialize` | Initializes and binds the existing owner in place | Success or initialization error |
| `prepare` / `instantiate` | Constructs reusable preparation / independent numerical ownership | A distinct prepared object / run |
| `execute` | Applies one complete transition to the existing run | Success or execution error |
| `observe` / checkpoint | Leaves numerical state unchanged | Independent observation / checkpoint |

A Rust `&mut` used while describing a physical operation identifies its destination;
it does not imply eager numerical mutation. Document this on every effect-producing
method. Coupled operations return one effect; callers compose effects using the
existing ordered or simultaneous `UpdatePlan`. Do not create another execution
lifecycle, state collection, scheduler, or serialization format in physics.

Review the actual downstream code in three rounds:

1. Declarations, distant batch initialization, parameter sources and fixed representations.
2. Ordered/simultaneous interactions, complete transitions and sampled observations.
3. Whole programs, custom project laws, checkpoint continuation and extension boundaries.

For every proposed convenience API, record the existing composition, the concrete
awkwardness, whether a local function suffices, and the decision. For each method,
check receiver mutation versus a distinct return, fallibility, ordering, and whether
its name makes deferred effects clear. Record implemented findings and verification
separately from pending work; passing a review is not performance evidence.

## Findings during downstream migration

Fandong’s simultaneous node update and its post-update influence observation are
different actions. Retaining the initial influence result without a refresh fixes
that result at initialization; it is not a reactive subscription. Compose the
strict threshold effect followed by a graph reduction written to the existing
influence destination in an ordered plan. The threshold effect still compares all
nodes against the same starting configuration. No helper or additional API is
needed. The existing independent reference and frozen snapshot detect this error.

Fandong’s `System::step` mutates the existing scientific run and returns only its
summary. Its public state and influence slices are read-only observations. Cast
and clone operations continue to return distinct ownership; reset replaces a
run only after validating its replacement inputs. Its independent integer Ising
engine must continue to use a separate implementation.
