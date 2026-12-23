# Ergonomics contract and review rounds

Apply the mathematical stack’s composition rule at the physics boundary. A new
convenience method needs evidence that existing public components cannot express
the operation clearly. Do not add parallel entry points, initializer setters,
representation setters, model-specific shortcuts, or legacy aliases.

| Action | Effect on receiver | Return |
| --- | --- | --- |
| `declare` | Creates a distinct declaration | New object or validation error |
| `with_initializer` | Attaches a recipe to the existing declaration | Success or validation error |
| `with_search_bounds` | Attaches existing mathematical dependencies to the existing rule | Success or validation error |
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

OmniFluid permits breaking alone, healing alone, both, or neither. A combined
remodeling method forced callers to supply irrelevant parameters or invent numeric
sentinels. Replace that combined entry point with `break_springs` and
`heal_springs`; compose both explicitly with an ordered plan when needed. Each
captures only its own physical parameters. This is a split between two independently
meaningful operations, not an additional convenience entry point or a boolean mode.

The Ising observable had a separate `evaluate(..., destination)` grammar. It now
uses the existing observation pattern:
`IsingEnergy::declare(&spins, &endpoints, &couplings, &fields).write_result_to(&mut energy)`.
This removes a method and keeps destination selection last, just like the kinetic
observable. It neither advances spins nor creates a second energy representation.

### Round 1: declaration and initialization

The three migrated cores choose the primary real representation once at binding.
Particle real roles agree through the physical schema; graph weights and fields
agree through mathematical constraints. DSES label/count ABIs remain independent,
using category/population lifetime bounds. Parameters may be assembled before
initializers attach. Private launch adapters bridge already represented historical
input once; they do not ask callers to select a type on every operation. No
project-specific initialization constructor was added to physics.

### Round 2: transitions and observations

Fandong composes strict thresholding and influence refresh. OmniFluid composes
mask sampling, independent breaking/healing, material coupling, force assembly,
integration, boundary enforcement and optional stochastic effects in its scientific
order. DSES retains its changing-abundance/event-order rules in one project kernel
using physical categorical state. Generalizing that project policy into another
physics method would duplicate composition and obscure scientific ownership.

DSES's old ensemble also generated two host pairing buffers, although the numerical
kernel already derived those indexed events. Remove the unused generators. Its
existing pairing accessor exposes the resolved rule and seed; the shared scientific
time supplies the sweep coordinate. No additional lifecycle API is needed.

### Round 3: complete ownership and continuation

OmniFluid now separates advancing the live authority from writing independent
observations to adapter projections. A checkpoint is the existing mathematical
`StateCheckpoint`, including private topology vacancy history and stochastic
counters. The legacy Workflow adapter captures it only at requested checkpoint
boundaries, including final capture. It adds no physical codec. A fresh-definition
restore regression checks both precisions after springs break and the thermostat
counter advances; the lower-layer regression additionally checks LIFO slot reuse.

This is a numerical-core migration. The legacy OmniFluid Workflow adapter still
maintains output projections, and actual external Workflow restart ingestion is
not established by the core restore test. A future adapter update should compose
the existing `Simulation`/`RunningSimulation` protocol so unsampled steps need no
host projection; it should not introduce another recording hook. The known
whole-process admission conflict with Fandong's planned 64 one-thread cases also
remains outside this numerical change. Neither limitation is a reason to add
project-specific APIs to math or physics.


OmniFluid's topology projection illustrates why independent observations and
in-place numerical changes differ. Clearing and refilling the previous legacy
network reused a private free-slot list with a linear search per insertion.
When topology agrees, the adapter keeps its derived projection and writes only
changed laws through the existing insertion operation. Deletions preserving the
remaining edge order compose existing removals and law updates. New or reordered
connections require a complete independent snapshot, built with the existing
constructor and bulk insertion, then assigned to the output projection. Its numerical
vacancy history remains in the mathematical authority. This composes existing
API, preserves serialized edge order, and avoids adding a reset or snapshot
constructor to physics. The complete frozen CPU comparison passes for both
precisions and one/four workers; performance qualification remains separate.

Particle observations use the same ownership distinction. Their existing bulk
constructor creates an independent native projection; assigning it replaces only
that output projection. The adapter preserves its dense or sparse storage and
checks the complete particle/component shape. It needs neither a new bulk setter
nor access to another crate's private storage. The live mathematical run and
previously held observations remain unchanged.

Checkpoint program identity includes scientific constants, seeds and operation
order. Run targets and recording cadence are operational policy; changing them
must not invalidate otherwise identical scientific continuation. OmniFluid's
fresh-definition regression checks that distinction in both precisions.

Breaking's deferred write set is also narrow: activity and private vacancy history.
Endpoint and constitutive-law outputs belong to healing. Rewriting unchanged laws
would create false simultaneous-write conflicts and unnecessary numerical copies.
A focused regression composes breaking with an independent simultaneous stiffness
edit. Both still read their starting state; only their actual destinations change.

Clamp and periodic boundaries likewise describe positional writes only. They need
positions and participation flags; velocity belongs to reflection. Independent
velocity effects can therefore compose simultaneously with a positional boundary.
If an otherwise unused role is needed for observation, retain it through the existing
mathematical `retain`/`State::include` mechanism. Do not add a physical initializer
or observation shortcut just to launch an unrelated role.

Derived validation facts likewise belong inside the existing prepared-kernel
factory. The spring operations use admitted per-run endpoint caches, rebuilt on
launch or restore, rather than asking users to prepare, refresh or invalidate a
topology object. Fresh current inputs must prove that every active pair belongs
to an unchanged canonical unique set. Edits or activations outside that proven
set are checked again; an inactive endpoint edit cannot authorize later activation.
Current numerical inputs, rest lengths and distance windows remain checked on
every execution. Cache contents never replace checkpointed physical state.

Attaching search bounds originally consumed and returned the remodeling rule.
It now mutates the existing declaration and returns only validation success, like
initializer attachment. This attaches existing mathematical dependencies and
creates no independent numerical owner. Declarations, preparation, independent
launches and observations still return distinct values when ownership requires it.

The later performance sweeps follow the same rule. DSES composes independent
indexed pair generation through the existing admitted CPU scope, then applies
events in their original order. Mathematical graph reductions use that scope for
independent rows while retaining each row's edge order. Neither needs a project
pool, a parallel-operation entry point, or another execution method.

The thermostat follows the same pattern for independent particle rows. Its
existing `thermalize` effect includes velocity and counter writes. Internal scoped
work does not change the declaration grammar, add a parallel variant, or ask the
user to manage random stream partitions.

OmniFluid's project-specific positional noise likewise composes the existing CPU
scope for large independent rows. One CPU keeps the same direct loop; multiple
CPUs retain global particle/component random coordinates. The existing private
result is published only after the scope completes. No project pool or public
parallel-noise method is introduced.

Inside math, publishing a consumed private result may move its allocation into
the existing canonical owner. Borrowed assignments still preserve their source,
and independent observations remain independent. This is an implementation of
the existing ownership contract; users do not choose another publication API.

The endpoint optimization likewise composes existing native reads with admitted
per-run storage. Comparing an exact represented snapshot avoids a new public
revision-token protocol or a manual invalidation method. Source equality is proved
at execution, and optional cache admission cannot become a numerical requirement.
An experiment using additional row-range helpers did not improve complete
one-CPU workload cost; those helpers were removed.

Physics also inherited math's distinction between axis names and element labels.
An internal comparison had accidentally required matching optional names. It now
composes the existing public index-set comparison: independently named components
can share the same ordered mathematical domain, while different labels still
error. No rename adapter or new compatibility method is needed.

The final cadence check also uses composition: prepare once, execute the existing
run repeatedly, then request the required independent observation. It needs no
bulk-run method or separate observation lifecycle. Preparation and recording cadence
remain explicit. The original per-step adapter measurement stays available, so
this simpler composition is not mistaken for a claim about every recording policy.

A private two-component force specialization preserved exact results but added
another helper for only a small, inconsistent cost benefit. It was rejected. The
shared dimension-independent loop remains the implementation.
