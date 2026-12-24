# Displacement of a persistent connection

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
