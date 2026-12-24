# W04 radial performance protocol

**Status** · Proposed for a separate performance run. The [correctness checks](README.md#resident-radial-motion) use synthetic projections. They establish no timing result.

## Question and scope

Measure recurring cost for the typed radial transition on a CPU and a resident GPU. Check whether the planner selects a competitive provider at two loads. Keep construction, compilation, allocation and upload separate from work repeated during a run. This first comparison covers one CPU caller, a GPU with host orchestration and a choice between them. A broader automatic qualification would also need eligible parallel and mixed strategies. Persistent connections and event selection need their own matched workloads.

## Fixed workloads

Use dimensionless binary64, Cartesian distance v1, a periodic square of side 16, radius 4, a zero-rest-length linear spring with stiffness $1/1024$ and classical RK4 with $h=1/64$. Use unwrapped positions and the nearest geometric image at each stage. Start at time zero. For logical particle $i$ starting at zero, set

$$x_i=((5i\bmod 61)/4,(11i\bmod 67)/4),$$

$$v_i=(((i\bmod 7)-3)/8,((i\bmod 5)-2)/8),\quad m_i=1+(i\bmod 3)/2.$$

Convert the small integers exactly into binary64 before division. No random input is involved. Use the same logical partner order, finite checks, physical clock and 256-lane kinetic energy tree for all comparisons.

| Particles | Steps per complete run | Steps per synchronized observation |
| ---: | ---: | ---: |
| 64 | 512 | 16 |
| 512 | 128 | 16 |

## Before timing

Use identical release toolchains and compiler settings with contraction disabled. Record all three revisions, build flags, executable identities, hardware, driver and runtime versions, CPU affinity and actual resource grants. Run one bounded job at a time. Cap the job at nine CPU equivalents and 8 GiB RAM. Pin the caller to one available CPU and use CUDA device zero. Stop after 30 minutes of campaign execution. Keep all partial records.

Prepare standalone native direct and indexed CPU paths and a native resident CUDA path with the same numerical law. The native paths must avoid staged dispatch. Reuse eligible optimized arithmetic and storage. Compare all intermediate energy values, final time, position and velocity bits and completed steps before accepting any timings. Reject a failed run, wrong required provider, changed initial conditions, incomplete comparison or differing numerical payload. Inspect correctness at the two workload sizes before collecting the first timing sample.

## Timing and analysis

1. Allow up to three complete diagnostic runs of each candidate per case for development and fixing projection estimates. Exclude these measurements from the comparison. Freeze projections, executables and the complete comparison list before the first warm-up.
2. For each case, run one unmeasured full warm-up per implementation followed by 19 complete paired rounds. Use a fresh process per invocation. Alternate the first workload by round. Within each round shuffle the fixed list of native direct CPU, native indexed CPU, native CUDA, staged required CPU, staged required GPU and staged automatic using Python's `random.Random(10404)` initialized once for the schedule. Record the order. This shuffle only orders jobs.
3. Measure setup through the initial kinetic energy. Measure recurring wall time from the first step through the last synchronized scheduled energy. Include every stage, search, status check, reduction and recurring transfer. Measure final field readback and teardown separately. Preserve raw integer nanoseconds, total wall time, selected provider, projections, payloads and resource records.
4. Pair each required CPU time with both native CPU times, each required GPU time with native CUDA and each automatic time with every listed native strategy in its round. For each comparison report the median ratio and the 14th smallest of 19 ratios as a conservative one-sided 95% upper confidence bound for the median, following the [W01 order-statistic method](../w01/QUALIFICATION.md#fixed-plan). Compare the bound with $11/10$ by exact cross multiplication. Require every applicable bound to be at most 1.10 before rounding. Retain excess and inconclusive results. No optional extension or pooling across cases.
5. Report setup and recurring costs separately. Identify any thermal drift, competing load, timing resolution or dependence that limits inference. Do not claim general planner qualification from this restricted strategy set.
