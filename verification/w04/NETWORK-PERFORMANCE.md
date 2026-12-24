# W04 · Performance with persistent springs

**Proposed.** This separate campaign would measure the [mixed spring network](../../docs/PARTICLES.md#mixed-execution) after its [correctness checks](README.md#mixed-spring-networks). The previous [radial results](../../docs/W04-RESULTS.md) have no connection solver.

## Question

Can the staged CPU and mixed paths each stay within 10% recurring overhead of the matching native implementations? Can automatic selection do so against every listed reference when exact selection, motion, transfers and synchronization all count? The result would apply only to the stated strategies, loads and observation cadence.

## Fixed model

Use dimensionless binary64, Cartesian distance v1, unwrapped coordinates in a periodic square of side 16, nearest images, unit masses, time zero and classical RK4 with step $1/32$. Use a zero-rest-length radial spring of stiffness $1/1024$ at distances at most 4 and a separate live spring of stiffness $1/128$. Use the [published stage and boundary order](../../docs/PARTICLES.md#persistent-spring-networks).

For logical particle $i=4g+j$, let $s=(g\bmod32)/2$ and set

$$x_i=((3g\bmod16)+js,(7g\bmod16)),\qquad v_i=(4j-6,0).$$

All integer inputs are exactly representable. Use explicit checked integer conversions. Each quartet has three possible links in rank order $(1,2),(0,1),(2,3)$ in local indices. Order quartets by increasing $g$. All particles have one incident site. Start with no links and an issue counter of zero. Resolve maximum cardinality among absent slots at distance at most $1/2$ after retiring active slots strictly beyond $3/4$. There is no immediate replacement of a retiring slot. The second endpoint receives momentum $(-1/64,0)$ at formation and $(1/64,0)$ at breakage. The first receives the opposite.

The relative speeds and different starting separations bring candidate slots through the periodic seam at different times. The first-ranked central slot can block two others under a greedy rule. Before timing, check that both sizes exhibit competing proposals, formation, survival and retirement. Preserve the observed counts. Stop for investigation if any expected behavior is absent.

| Particles | Steps | Slots | Synchronized observation interval |
| ---: | ---: | ---: | ---: |
| 64 | 512 | 48 | 16 |
| 512 | 128 | 384 | 16 |

## Fixed comparisons

Use a single release build with contraction disabled on both processors. Keep identical logical force order, finite checks, mass checks, ID order, impulse arithmetic and the 256-lane kinetic reduction. All inputs start on the host. Native implementations may reuse the same numerical routines and CUDA kernels. They must bypass program preparation and staged dispatch.

1. Native CPU with direct radial search.
2. Native CPU with indexed radial search.
3. Native mixed execution with resident CUDA motion and exact CPU selection.
4. Staged required CPU.
5. Staged required mixed.
6. Staged automatic with a grant for both processors and no preferences.

Check the selected provider and the declared exchange bound. No pure GPU strategy currently implements this complete law. Replacing the objective or omitting a boundary would invalidate the comparison. Compare the initial kinetic energy and ID field, both after every 16 steps, the complete final positions and velocities, time and step count bit for bit. Require a complete matching preflight at both sizes before warm-up. Reject any later mismatch.

## Schedule and limits

Use one fresh process at a time on logical CPU 2 and CUDA device zero on the RTX 4090. Apply the verified nine-CPU-equivalent and 8 GiB host-memory ceilings. Stop within 30 minutes of campaign execution, including diagnostics. Preserve all partial files. Reserve at most 270 seconds for at most three unscored diagnostic invocations per implementation and size, including any transfer calibration, and at most 1,530 seconds for qualification.

Record hardware, software, pins, flags, executable identities, parameters, actual providers, traffic and resource records. Fit placement estimates only on excluded diagnostics. Charge CPU selection in mixed compute costs, and price both byte directions and synchronization once. Freeze the projections, executable and strategy list before warm-up. Keep the estimates fixed across scored runs.

Use one excluded warm-up per path and size, then 19 paired rounds. Start with 64 particles in odd rounds and 512 in even rounds. Initialize Python's `random.Random(10405)` once. For each size in each scored round shuffle a fresh copy of the six entries in the order above. Preserve order, payloads, provider names and all four integer wall times. Setup includes initial observations, compilation and upload. Recurring time includes every step, search, selection, status check, transfer and scheduled observation. Completion covers final readback and teardown. Total spans all three intervals before serialization.

Apply the [paired method](RADIAL-PERFORMANCE.md#timing-and-analysis) independently to each size. Compare required CPU with both CPU references, required mixed with native mixed, and automatic with all three references. For each comparison use the median and the 14th smallest of 19 paired recurring ratios. Require every upper bound to be at most $11/10$ by exact arithmetic. Keep failures and inconclusive results. Do not pool sizes, extend the run or discard outliers. Report drift, timer resolution and dependence limits separately.
