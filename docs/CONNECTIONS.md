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
