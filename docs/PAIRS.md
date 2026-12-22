# Native particle operations

These f64 slice operations run on the calling thread. They do not construct a staged state or allocate backend resources. The particles feature enables all three.

Use reduced units with unit mass, energy and length. For distance r below cutoff c, define the potential as u(r) minus u(c) minus (r−c)u′(c), where u(r) = 4(r⁻¹²−r⁻⁶). The outward force is −u′(r)+u′(c). Both are zero beyond the cutoff.

The periodic interaction returns one force vector per input position plus the unique-pair potential and virial. Supply a cubic side greater than twice the cutoff. Positions may be unwrapped. The interaction rebuilds the cell list on each call.

For velocity Verlet, kick for half a step using the old accelerations, drift for a full step, reevaluate accelerations, then kick for another half step. The same constant-dimensional slice operations can update planar orbits. The caller owns the step size, the conversion from forces to accelerations, and the state.
