# Physical equations and scientific correspondence

These reusable components do not change project scientific models. The following
specification and the source correspondence define the implemented meanings.

## Particles and radial interactions

Particle i has r_i, v_i, a_i, inverse mass mu_i >= 0 and Boolean alive/rigid flags.
Rigid particles exert forces but receive no dynamical changes. Forces and kinetic
observations take an explicit selection; integration/thermostats/boundaries use alive,
nonrigid particles. Kinetic and thermal operations require selected mu_i > 0.

For active unique canonical spring edge i < j, d = r_i-r_j and s = sqrt(sum d^2):

    F_i = d [-k(s-l)/s]; F_j = -F_i
    a_i += F_i mu_i; a_j += F_j mu_j

Require l >= 0; signed k is permitted as in PiP. Inclusive optional distance windows
satisfy 0 <= minimum <= maximum. Contributions accumulate in edge-slot and component
order into existing acceleration. Clear acceleration once before force assembly.
The legacy numerical exclusion sum(d^2) <= native epsilon contributes zero, preserving
PiP trajectories. Nonfinite intermediates and unrepresentable results error.
Standalone Hooke radial force is -k(s-l), also defined at zero. Standalone power law
is k/s^alpha for s>0; singularity and denominator underflow error. Physical units
and interpretation of the signed strength remain with the caller.

## Evolution

Explicit Euler: r' = r + v dt; v' = v + a dt.
Semi-implicit Euler: v' = v + a dt; r' = r + v' dt.
Require dt > 0. Neither clears acceleration. Physical clock is an explicit coupled
t' = t + dt, n' = n + 1 update. Counter exhaustion is an error, never wrapping.

OmniFluid's archived resistance law reads old velocity for both outputs:

    a' = a - resistance * v_old * mu; v' = damping * v_old

Require nonnegative coefficients; subsequent integration must not damp spring impulses.
Box bounds are finite minimum < maximum. Clamp changes positions only; periodic
wrap gives [minimum, maximum); reflection reduces overshoots modulo twice the width
and reflects velocity orientation. Wrapping positions does not implement periodic
minimum-image interactions. Unrepresentable boundary reduction errors.

### Dense linear spring evolution

`LinearSpringNetwork` models fixed, unit-mass particles with symmetric,
nonnegative spring coefficients and zero rest length. For each independent
component, the acceleration is `a_i = sum_j k_ij (x_j - x_i)`. The model
stores the off-diagonal coefficients and negative row sums in a dense matrix
and computes acceleration with a matrix product. It then applies semi-implicit
Euler, advancing velocity before position. Matrix-product providers can use
different floating-point reduction orders. Choose the time step for the
stiffness of the physical system.

## Thermal bath and kinetic observations

The exact Ornstein-Uhlenbeck velocity step is

    c = exp(-gamma dt)
    v' = c v + sqrt(tau mu max(0, 1-c*c)) z

Require gamma >= 0, tau >= 0, dt > 0 and selected mu > 0. Tau is k_B T. Use math's
native-precision Gaussian mapping at (counter, purpose, particle, component), with
explicit seed/method. A successful call advances its declared counter once.

Kinetic energy is sum_i (1/mu_i) sum_components(v_ic^2)/2, in particle/component order.
Thermal energy is 2E/(selected_count*component_count), without COM subtraction. Empty
energy is zero; empty temperature errors. Parallel block reduction equality is not
claimed. Floating intermediate/output failures follow the finite math policy.

## Discrete transitions and exact observations

Category labels are exact zero-based category ordinals; counts include absent taxa
and equal the full label histogram. An ordered event reads current source and target
labels and copies source to target precisely when u < p(source,target). Equal labels
do nothing. Require probabilities in [0,1], draws in [0,1) and valid site ordinals.
Math's replace_label supplies checked local count transfers. Labels and counts are
published together. Pair generation and seeded/random-target choices remain project
policy, supplied as explicit event data rather than silently redefined here.

Strict threshold dynamics writes x_i' = (I_i > theta_i), including false at equality.
The graph composition reuses math's selected-weight sum normalized by total degree,
including inactive neighbors. Isolates have I=0; graph order and uniform-weight
prefix rounding remain math-owned. Initial states are not clamped.

The exact integral Ising observable is

    H = -sum_edges J_ij s_i s_j - sum_i h_i s_i.

Spins are exactly -1 or +1. Independent integer ABIs are decoded exactly into admitted checked i128 working
arrays; values/intermediates outside that range error. The result must fit its
fixed destination ABI. Analytic versus decision-equivalent Fandong fields, fixed/two-cycle detection
and campaign acceptance remain project-owned; these energies are never relabelled.

## Provenance

Equations/order come from Physics-in-Parallel bbf9763cdaa66dad1c229a9aee2708d19423269a
(models/particles integrator, spring_network, thermostat, observe and boundaries),
OmniFluid 73511d0b1f85d928d1b0cfc551e9b41b6b11a322 (physics/archive_dynamics),
DSES b14427e9e8d66a7b36e307ba8671239772a0f925 (replacement), and Fandong
ff6f54d9507f442fa94df857de3045141d43ec37 (model.md and core).
Preserved reference outputs retain their original source/hash provenance. Baselines
are compared, never regenerated from this implementation.

## Changing spring topology

Breaking removes nonstructural active edges when separation exceeds the declared
positive break distance or is <= native epsilon. Healing considers alive nonrigid
pairs within a positive radius, excluding coincident/tiny pairs and existing edges.
It reuses vacant nonstructural slots in checkpointed LIFO order, then extends the
occupied prefix within the declared capacity. It assigns the declared stiffness and
rest length = separation * nonnegative rest-length scale, and disables a reused
slot's distance window. Structural slots are never repurposed. Current positions
rebuild the mathematical nonperiodic spatial cells; explicit optional search bounds
preserve the caller's partition/order. Capacity exhaustion reports an error before
any topology/law result is published. Workspace and cache payload are admitted
before allocation. The current policy uses deterministic provider candidate order;
scientific modifications to selection/order must be explicit.
