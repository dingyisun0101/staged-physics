# Persistent connections

## Endpoint roles and lifetime

A [connection](../src/connection.rs) carries a `ConnectionId`, a mathematical endpoint key and an image rule. The [native search](https://github.com/dingyisun0101/staged-math/blob/42e4d10ce85d46616add52091dd047fcda44d3bd/docs/CONTRACT.md#unordered-and-directed-neighbors) visits each geometric pair once and can supply both orientations. Choose the mode to express the relationship.

- `PairMode::Unordered` uses the smaller logical index first, including when looking up the image. Exchanging the endpoints gives the same key.
- `PairMode::Directed` uses source then target. Eligibility, lifetime, image, physical history and breakage can differ in each direction. A law may accept one direction, both or neither. The law determines the contributions to each endpoint in either mode.

```rust
use staged_physics::{Connection, ConnectionId, math::{CartesianSpace, PairMode}};

let space = CartesianSpace::periodic([10.0])?;
let positions = [[0.5], [9.5]];
let pair = PairMode::Directed.pair(1, 0).unwrap();
let link = Connection::continuous(ConnectionId(17), pair, &space, &positions)?;
assert_eq!(link.displacement(&space, &positions)?, [1.0]);
```

The native constructor accepts the ID assigned by the model's lifecycle transition. That transition must ensure lifetime uniqueness and preserve its assignment state. Several IDs can share one endpoint key. Treat the logical point set and its order as part of the declaration. The endpoint key is local to that set. Backend storage permutations must preserve the mapping.

Evaluate existing links independently of the search for new partners. On restart, restore the ID, pair mode, both logical endpoints and image with `Connection::new`. Additional physical attributes follow the ID. The [direction tests](../verification/w04/README.md#independent-directions) check that a surviving reverse link continues after leaving formation range.

## Shared capacity

A model can constrain how many active connections use each particle. Each [capacity declaration](../src/capacity.rs) takes a slice of unsigned 64-bit limits in logical particle order. A zero limit forbids any use of that resource. Omit the check for independent interactions.

| Constraint | Site consumed by each active connection |
| --- | --- |
| `ConnectionCapacity::Incident` | One at each endpoint, for either pair mode |
| `ConnectionCapacity::Outgoing` | One at the source of a directed link |
| `ConnectionCapacity::Incoming` | One at the target of a directed link |

Supply the complete proposed set for that resource. Count surviving connections, including ones outside the formation radius, and all proposed formations. A retired connection releases its site. Separate lifetimes count separately even when they have the same endpoint key. For a model with several limits, check all applicable constraints before publishing any changes.

```rust
use staged_physics::{CapacityError, ConnectionCapacity, math::PairMode};

let ab = PairMode::Unordered.pair(0, 1).unwrap();
let ac = PairMode::Unordered.pair(0, 2).unwrap();
let sites = ConnectionCapacity::Incident(&[1, 1, 1]);
let mut scratch = [0; 3];
sites.check([ab], &mut scratch)?;
sites.check([ac], &mut scratch)?;
assert_eq!(sites.check([ab, ac], &mut scratch),
    Err(CapacityError::Exceeded { particle: 0, limit: 1 }));
```

The check tests feasibility. When several feasible subsets exist, the interaction law needs a selection rule. The check never chooses a winner by input order. It reports the lowest overfull particle index for a well-formed set. Invalid declarations have separate errors, including an unrecognized endpoint or a direction-specific limit applied to an unordered pair.

The native check resets one scratch counter per particle and visits each supplied connection once. Reuse scratch across checks. Only the selected set can advance connection state and ID assignment. Restore model limits as fixed model data or checkpointed fields. Counts are derived again from the active set. The [host checks](../verification/w04/README.md#shared-capacity) include conflict, restart and order invariance.

## Selecting new connections

For a fixed memory grant, use `FormationSelector::bounded(rule, particles, candidates)` for selection alone or `ConnectionBoundary::bounded(rule, particles, active, candidates)` for a complete boundary. The matching `storage_bytes` queries include the worst-case internal solver scratch. Count all live rows including retiring links and all submitted proposals before stochastic filtering. A maximum-cardinality workspace supports either rule. A priority workspace supports priority alone. Excess rows or an unsupported rule return `SelectionError::WorkspaceExceeded` before invoking predicates. The original constructors retain on-demand growth. See [per-run storage](PARTICLES.md#per-run-storage).

At a formation boundary, apply breakage first. Pass surviving pairs and eligible new events to the [selector](../src/selection.rs). Each supplied limit covers the whole batch. An overfull survivor set is an error. Selection never evicts a survivor. The result contains only accepted new events, in rank order.

Each event has a model priority and a stable key unique within this selection. Larger signed priorities come first. Ties use the smaller unsigned key. The model can rank events by any criterion before calling the selector. A key must identify the same event across discovery orders and restarts. A repeated pair needs distinct event keys for separate proposals. The lifetime ID is assigned later.

| Model rule | Objective | Winner with one site each and BC ranked first |
| --- | --- | --- |
| `FormationRule::Priority` | Accept the next highest-ranked event that fits until the list ends | BC |
| `FormationRule::MaximumCardinality` | Maximize new connections, then prefer inclusion at the first differing rank | AB and CD |

```rust
use staged_physics::{
    ConnectionCapacity, FormationCandidate, FormationRule, FormationSelector,
    math::PairMode,
};

let [ab, bc, cd] = [0, 1, 2].map(|i| PairMode::Unordered.pair(i, i + 1).unwrap());
let candidates = [
    FormationCandidate { key: 7, pair: ab, priority: 0 },
    FormationCandidate { key: 9, pair: bc, priority: 10 },
    FormationCandidate { key: 8, pair: cd, priority: 0 },
];
let sites = [ConnectionCapacity::Incident(&[1; 4])];
let mut selector = FormationSelector::new(4)?;

let first = selector.select(FormationRule::Priority, &sites, &[], &candidates)?;
assert_eq!(first, &[candidates[1]]);
let most = selector.select(FormationRule::MaximumCardinality, &sites, &[], &candidates)?;
assert_eq!(most, &[candidates[0], candidates[2]]);

let held = selector.select(FormationRule::MaximumCardinality, &sites, &[bc], &candidates)?;
assert!(held.is_empty());
```

The [math matcher](https://github.com/dingyisun0101/staged-math/blob/7382bdade8c8da084366832531f9e286f38ab932/docs/CONTRACT.md#ranked-pair-matching) uses the order of events. Priority magnitudes are never added. The model chooses the rule explicitly. A provider must preserve it, including tie resolution. A model using randomness to decide eligibility or priority must address the draw by a stable logical event before selection.

Reuse the workspace for the same logical particle count. It retains candidate and matching buffers as the set changes. Ranking and checking survivors recur at each call. Exact selection can require multiple matching searches. Only after successful selection may the transition assign IDs and publish the complete result. Record the rule, key and priority conventions with the model revision. See the [restart checks](../verification/w04/README.md#formation-selection).

## Formation and breakage at a boundary

The law evaluates each live connection and each proposed formation once at the declared boundary, using the state for that boundary. Both predicates can be deterministic, stochastic or a combination. A stochastic predicate compares a uniform sample $U$ with a finite dimensionless probability $p$ in $[0,1]$. It succeeds exactly when $U < p$. A zero probability never succeeds and one always succeeds. The probability applies to one check. Changing how often the model checks can change the physical process. No rate conversion or event search between boundaries is implicit.

1. Test each active connection for breakage. A broken link releases its sites. The remaining links reserve theirs even outside search range.
2. Test each eligible event for a formation attempt. Only successful attempts enter [selection](#selecting-new-connections). Their final chance of forming also depends on the other attempts and the shared limits.
3. Return broken IDs in ascending order and accepted new events in rank order. The model controls which pairs it proposes, including whether to allow an immediate reconnection. Give every winner a fresh ID and publish the complete update atomically.

The [native boundary](../src/boundary.rs) reads borrowed inputs, keeps reusable scratch and returns a proposal. `ConnectionChanges<'a, D>` borrows the active rows and workspace. Read the accepted slices with `breakages()` and `formations()`, or visit both in order with `events()`. Keep the active slice alive until the proposal has been consumed. The boundary never issues IDs or advances time. Supply pure predicates. For deterministic laws, they can simply return the model's conditions without registering any randomness. Validate probability parameters before evaluating the batch.

The row index belongs to the workspace. With the same row count, `ConnectionOrder` first checks whether the previous permutation puts the current IDs in strictly increasing order. If it does, one pass establishes both order and uniqueness. Otherwise it sorts the indices and checks for duplicates. A different row count rebuilds the index. Paired input uses the same buffer to validate correspondence keys before ordering by lifetime ID. A retry or checkpoint restore always reads the current links. No row index enters a checkpoint.

### Indexed connection trials

Register the [connection purposes](../src/trials.rs) with the math experiment. The defaults use the following coordinates with the resolved stream seed and the logical boundary number. For independent laws, give each its own pair of purpose names.

| Test | Purpose | Item | Component | Draw |
| --- | --- | --- | --- | --- |
| Formation | `staged_physics.connection.formation.v1` | Stable proposal key | 0 | 0 |
| Breakage | `staged_physics.connection.breakage.v1` | Local lifetime ID for independent cases, explicit pairing key for paired cases | 0 | 0 |

The registered sample is the [indexed binary64 uniform](https://github.com/dingyisun0101/staged-math/blob/7382bdade8c8da084366832531f9e286f38ab932/docs/RANDOM.md#choose-a-sampler-before-placement). Its grid consists of $k/2^{53}$ for integers $0 \le k < 2^{53}$. The strict comparison accepts $\lceil 2^{53}p \rceil$ grid points. This resolution matters for very rare events. Paired cases share the uniform at corresponding events. Different probabilities and competing formations can still produce different outcomes. Establish correspondence explicitly when lifetime histories differ.

```rust
use staged_physics::{
    Connection, ConnectionBoundary, ConnectionCapacity, ConnectionEvents, ConnectionId,
    ConnectionImage, ConnectionProbability, FormationCandidate, FormationRule,
    math::{PairMode, random::{ExperimentRng, Stream}},
};

let events = ConnectionEvents::default();
let experiment = ExperimentRng::splitmix64_v1(
    71, [Stream::independent("chain", 0)], events.purposes(),
)?;
let stream = events.bind(&experiment, "chain", 0)?;
let on = ConnectionProbability::new(0.75)?;
let off = ConnectionProbability::new(0.25)?;
let mut boundary = ConnectionBoundary::new(3)?;
let ab = PairMode::Unordered.pair(0, 1).unwrap();
let bc = PairMode::Unordered.pair(1, 2).unwrap();
let links = [Connection::<1>::new(ConnectionId(17), ab, ConnectionImage::Nearest)];
let proposals = [FormationCandidate { key: 8, pair: bc, priority: 1 }];

let draws = stream.at(1);
let changes = boundary.resolve(
    FormationRule::Priority, &[ConnectionCapacity::Incident(&[1; 3])],
    &links, &proposals,
    |link| draws.breakage(link.id(), off),
    |event| draws.formation(event, on),
)?;
assert_eq!(changes.breakages(), &[ConnectionId(17)]);
assert_eq!(changes.formations(), &proposals);
```

Prepare the stream and workspace once. Save the experiment record, case, replicate, event mapping, probability law, selection rule, active lifetimes, ID assignment state and next logical boundary. A failed or rejected step retains the preceding values. Retry with the same boundary number. A successful step advances that number exactly once, including when no candidates exist. Check for counter exhaustion before publishing. The [host checks](../verification/w04/README.md#indexed-connection-trials) cover restart and failure.

### Pairing lifetimes across cases

An extra formation can shift every later serial number in one case. Keep the local `ConnectionId` for state, retirement and publication. In a paired experiment, attach a `ConnectionPairingKey` to each live link. The model assigns the same key to corresponding lifetimes across cases and distinct keys to unrelated lifetimes. This includes links present in only one case. A key is independent of an endpoint pair, a proposal key used for one boundary and a storage row. Distinct simultaneous lifetimes on the same endpoints need separate keys.

`bind` checks for an independent case and uses the lifetime ID. `bind_paired` checks the [declared comparison group](https://github.com/dingyisun0101/staged-math/blob/7437a1b8851db02ff5e09aafbf33656991d05d53/docs/RANDOM.md#declare-the-relationship-between-cases) and requires a pairing key for breakage. Both use the proposal key for formation. A mismatch in binding mode fails during setup. When revisiting an earlier paired experiment that deliberately aligned local IDs, supply the original numeric items as explicit pairing keys to reproduce its draws.

```rust
use staged_physics::{
    Connection, ConnectionBoundary, ConnectionEvents, ConnectionId, ConnectionImage,
    ConnectionPairingKey, ConnectionProbability, FormationRule, PairedConnection,
    math::{PairMode, random::{ExperimentRng, Stream}},
};

let events = ConnectionEvents::default();
let experiment = ExperimentRng::splitmix64_v1(71, [
    Stream::paired("A", 0, "test"),
    Stream::paired("B", 0, "test"),
], events.purposes())?;
let ab = PairMode::Unordered.pair(0, 1).unwrap();
let off = ConnectionProbability::new(0.5)?;
let mut boundary = ConnectionBoundary::new(2)?;

for (case, id) in [("A", ConnectionId(18)), ("B", ConnectionId(19))] {
    let stream = events.bind_paired(&experiment, case, 0)?;
    let active = [PairedConnection {
        link: Connection::<1>::new(id, ab, ConnectionImage::Nearest),
        key: ConnectionPairingKey(9),
    }];
    let draws = stream.at(12);
    let changes = boundary.resolve_paired(
        FormationRule::Priority, &[], &active, &[],
        |row| draws.breakage(row.key, off), |_| false,
    )?;
    assert_eq!(changes.breakages(), &[id]);
}
```

Assign the key when the formation is accepted and keep it with that lifetime through movement, reordering, compaction and restart. Publish or discard the association with the ID. Save each active ID and key, the mapping convention and any state needed to issue future keys. Use a fresh key for a new lifetime. The paired boundary rejects duplicate active keys before evaluating a breakage predicate and reports retirements by local ID. The model owns correspondence across runs and the history of retired keys. The [paired checks](../verification/w04/README.md#paired-lifetimes) exercise diverging histories and restart.

## Impulses on accepted connection changes

A model may declare a signed momentum change at each endpoint of a broken or newly formed link. Resolve membership first. Surviving links, failed trials and candidates that lose site competition contribute nothing. A link that breaks and reforms at the same boundary contributes two distinct events. A model without impulses uses the ordinary boundary alone.

Each [impulse law](../src/connection_impulses.rs) reads the same state immediately before the jumps. Keep positions fixed. For particle $i$ sum its incident event contributions in binary64, starting at zero. Visit breakages by increasing local lifetime ID, then formations by decreasing priority and increasing proposal key. Apply [one velocity jump](STOCHASTIC.md#a-discrete-change-of-momentum) per particle using the total momentum change $J_i$ and its positive finite mass $m_i$.

$$J_i = \sum_e J_{e,i}, \qquad v_i^+ = v_i^- + J_i/m_i.$$

The endpoint order is canonical for unordered links and source then target for directed links. `PairImpulse::balanced(j)` supplies $-j$ to the first endpoint and $j$ to the second. Explicit endpoint vectors can also describe exchange with an external system. The law owns momentum and energy accounting. No restitution, damping or energy correction is implicit.

```rust
use staged_physics::{
    Connection, ConnectionBoundary, ConnectionEvent, ConnectionId, ConnectionImage,
    ConnectionImpulses, FormationCandidate, FormationRule, Impulse, Mass, PairImpulse,
    math::PairMode,
};

let ab = PairMode::Unordered.pair(0, 1).unwrap();
let bc = PairMode::Unordered.pair(1, 2).unwrap();
let active = [Connection::<1>::new(ConnectionId(17), ab, ConnectionImage::Nearest)];
let proposals = [FormationCandidate { key: 8, pair: bc, priority: 1 }];
let mut boundary = ConnectionBoundary::new(3)?;
let mut impulses = ConnectionImpulses::<1>::new(3)?;
let changes = boundary.resolve(
    FormationRule::Priority, &[], &active, &proposals, |_| true, |_| true,
)?;
let before = [[1.0], [0.0], [0.0]];
let masses = [Mass(2.0), Mass(1.0), Mass(4.0)];
let after = impulses.velocities(&changes, &masses, &before, |event| {
    Ok(match event {
        ConnectionEvent::Breakage { .. } => PairImpulse::balanced([Impulse(2.0)]),
        ConnectionEvent::Formation(_) => PairImpulse::balanced([Impulse(1.0)]),
    })
})?;
assert_eq!(after, &[[0.0], [1.0], [0.25]]);
```

A law can return `PairImpulse::NONE` for an event with no jump. Reuse the workspace across boundaries. The returned velocities are a private proposal. Publish them together with the integrated positions, changed links, new IDs, pairing data and event progress after all checks succeed. Reject invalid dimensions, masses, velocities, contributions, intermediate sums or final velocities. A failed step leaves the prior state and accepted event coordinates intact. A restart from a completed boundary begins with the updated velocity. See the [host checks](../verification/w04/README.md#connection-impulses).

## Displacement of a persistent connection

Each interaction law selects a [connection image](../src/connection.rs). The choice affects the force and any breakage rule that depends on separation. The native operation is available in the default build.

```rust
use staged_physics::{ConnectionImage, math::CartesianSpace};

let cell = CartesianSpace::periodic([10.0])?;
let a = [0.0];
let nearest = ConnectionImage::Nearest;
let bond = ConnectionImage::continuous(&cell, a, [4.9])?;

assert_eq!(nearest.displacement(&cell, a, [5.1])?, [-4.9]);
assert_eq!(bond.displacement(&cell, a, [5.1])?, [5.1]);
```

Both rules start with the shortest displacement. For a unit spring the force on the second endpoint is the negative of that displacement. At 5.1 the nearest-image spring pulls toward the copy of the first point at 10. The continuous spring still pulls toward 0.

- `Nearest` selects the closest image at every evaluation. It carries no crossing history.
- `continuous` selects the closest image at formation and retains the signed translation of the second endpoint relative to the first. Keep the endpoint order and box fixed. A newly formed connection starts a fresh lifetime, even when its endpoints have interacted before.

The [math contract](https://github.com/dingyisun0101/staged-math/blob/c44e24472444927dcf11ab0b7f44624041d58af8/docs/CONTRACT.md#following-a-particular-image) defines the tie rule, integer range and checked displacement. In open space both rules give the direct displacement.

## Wrapped motion and restart

With unwrapped positions, retain the original image. With wrapped positions, supply each endpoint's actual signed crossing counts since the starting state. A positive crossing removes a period from that coordinate. For example, in a box of length 10, a move from 9 to 11 ends at 1 with one positive crossing. The same final coordinate could also result from moving from 9 to 1 without crossing.

```rust
let image = ConnectionImage::continuous(&cell, [9.0], [1.0])?;
let candidate = image.after_crossings(&cell, [0], [1])?;
assert_eq!(candidate.displacement(&cell, [9.0], [2.0])?, [13.0]);
assert_eq!(image.displacement(&cell, [9.0], [12.0])?, [13.0]);
```

A stage can use a private candidate derived from its starting image and crossings. Evaluate the next stage from its own declared inputs. Publish the accepted image together with the accepted positions. A rejected trial leaves both unchanged.

Identify the law, endpoint ordering, geometry, coordinate convention and image rule in the checkpoint model revision. Save the signed offset of each continuous connection alongside its ID, endpoints and physical history. Restore that offset with `ConnectionImage::Continuous(saved)`. Calling `continuous` again would discard the accumulated crossings. The [host checks](../verification/w04/README.md#persistent-images) exercise this contract with a portable checkpoint.
