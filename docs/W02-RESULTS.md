# W02 · Standalone and composed spring-chain performance

**All 64 paired comparisons passed.** On the recorded i9-13900KF and RTX 4090, the largest upper bound on recurring overhead was 8.85% for four-worker BAOAB followed by a signed impulse. Its median paired overhead was 8.00%. The exact upper ratio was 321337266/295214387. The ceiling was 1.10 before rounding.

| Staged grant | Comparisons passed | Largest upper ratio | Native comparator at that bound |
| --- | ---: | ---: | --- |
| Serial CPU | 8 / 8 | 1.0729 | Serial CPU |
| Four CPU workers | 16 / 16 | 1.0885 | Four CPU workers |
| Required GPU | 8 / 8 | 1.0744 | CUDA |
| Automatic | 32 / 32 | 1.0782 | CUDA |

The largest bound for each grant came from BAOAB with a signed impulse. Automatic selected resident CUDA for all eight cases with the stated projections. In deterministic RK4 the fastest native median came from the mixed split at 13.98 ms, ahead of native CUDA at 14.54 ms. Automatic took 10.21 ms and met the bound against both. This comparison measures the placement outcome for this grant and these workloads. The projection inputs are fixed and the native split is one candidate partition.

## What the timings cover

Each invocation used 131,072 sites and 64 steps between synchronous boundaries. Cases with a bath used 256 steps. Other cases used 512. The chain returned the complete scheduled energy trace and both final fields. Local velocity updates returned the final velocities. All cases returned active event coordinates.

Startup and final readback matter for short jobs. For example, the automatic BAOAB plus impulse run had median setup of 176.52 ms, recurring work of 6.67 ms and completion of 50.86 ms. Its median full time was 233.67 ms. The recurring bound applies to repeated work with prepared state. A workload that repeatedly creates plans must include the corresponding creation costs.

The [protocol](../verification/w02/QUALIFICATION.md) fixed the design before qualification. A single sequential job ran 24 reference processes, 64 unscored warm-ups and 1,216 measured fresh processes in 19 randomized rounds. No samples were removed. For each eligible pair, the 14th smallest recurring-time ratio gives a one-sided upper bound on the median with 96.82% individual coverage under independent rounds. This coverage applies separately to each comparison. CPU scheduling and shared machine load can correlate runs. The results do not imply a simultaneous confidence level for all 64 comparisons.

## Correctness and provenance

Every measured payload and warm-up matched the corresponding native digest. Host results matched the whole-array solver. Nonthermal payloads agreed across providers. For CUDA and mixed thermal outputs, the largest absolute error divided by one plus the absolute reference value was 3.48 × 10⁻¹⁵ against a limit of 2 × 10⁻¹¹. All counters agreed exactly. Native normal transforms can differ in their low bits across providers. These checks cover the prescribed discrete calculations. They leave long-run equilibrium accuracy and arbitrary callbacks outside the performance claim.

The [measured physics revision](https://github.com/dingyisun0101/staged-physics/tree/d8481d143796e311583136b9b9e1f3b20f1abe86) used [math](https://github.com/dingyisun0101/staged-math/tree/3cb112a8d66dfeb47b70d08988c329ddb9564097) and [compute](https://github.com/dingyisun0101/staged-compute/tree/1ae2ead787db4bc28dc2aacd6d0c9ab509d57bcf) with Rust 1.100.1, native CPU instructions, one release code generation unit, NVRTC 12.4 and driver 580.196.07. The [receipt](verification/w02-paired.json) contains the raw ordered nanosecond timings, actual dispatches, reference errors, digests, build metadata and exact ratios. The [resource record](verification/w02-limits.json) preserves the measured limits and usage with local command paths and cgroup identity omitted. The [reproduction guide](../verification/w02/README.md) explains how to run the [offline verifier](../tools/check_w02.py) or collect new evidence.

Three fresh Git consumers resolved the measured revisions with one direct staged dependency each. The standalone compute consumer passed serial and parallel partition tests. The math consumer ran the word and real laws without compute. The physics consumer reproduced the [combined example](../examples/langevin.rs) on both providers. Its final archives matched the corresponding uninterrupted run and separate-process restart from step 19. The cross-provider restore attempts failed with `IncompatibleCheckpoint`, as required for different normal transforms.

## Paired recurring ratios

Each cell gives the median and the one-sided upper bound, separated by a slash. Columns identify the native strategy. Bold cells exceed the exact 1.10 limit. A dash indicates an ineligible comparison. Values below one favor staged execution.

| Case | Staged | CPU 1 | CPU 4 | CUDA | Mixed |
| --- | --- | ---: | ---: | ---: | ---: |
| word | cpu1 | 0.8521 / 0.8619 | – | – | – |
| word | cpu4 | 0.3228 / 0.3233 | 0.8297 / 0.8328 | – | – |
| word | cuda | – | – | 0.6218 / 0.6360 | – |
| word | automatic | 0.0019 / 0.0019 | 0.0049 / 0.0060 | 0.6134 / 0.6298 | 0.0566 / 0.0582 |
| real | cpu1 | 0.8808 / 0.8879 | – | – | – |
| real | cpu4 | 0.3222 / 0.3312 | 0.8521 / 0.8608 | – | – |
| real | cuda | – | – | 1.0015 / 1.0049 | – |
| real | automatic | 0.0037 / 0.0037 | 0.0096 / 0.0129 | 1.0064 / 1.0087 | 0.1134 / 0.1137 |
| bath | cpu1 | 0.9042 / 0.9109 | – | – | – |
| bath | cpu4 | 0.3407 / 0.3442 | 0.9013 / 0.9094 | – | – |
| bath | cuda | – | – | 0.9998 / 1.0030 | – |
| bath | automatic | 0.0062 / 0.0062 | 0.0163 / 0.0168 | 1.0020 / 1.0027 | 0.3786 / 0.3823 |
| bath-word | cpu1 | 0.9459 / 0.9523 | – | – | – |
| bath-word | cpu4 | 0.3659 / 0.3679 | 0.9719 / 1.0117 | – | – |
| bath-word | cuda | – | – | 1.0014 / 1.0019 | – |
| bath-word | automatic | 0.0056 / 0.0056 | 0.0148 / 0.0173 | 1.0022 / 1.0071 | 0.3448 / 0.3469 |
| rk4 | cpu1 | 0.9835 / 0.9912 | – | – | – |
| rk4 | cpu4 | 0.3755 / 0.3774 | 0.8985 / 0.9175 | – | – |
| rk4 | cuda | – | – | 0.7008 / 0.7343 | – |
| rk4 | automatic | 0.0912 / 0.0968 | 0.2304 / 0.2720 | 0.7331 / 0.7381 | 0.7284 / 0.7776 |
| rk4-word | cpu1 | 1.0539 / 1.0603 | – | – | – |
| rk4-word | cpu4 | 0.3919 / 0.4148 | 1.0518 / 1.0658 | – | – |
| rk4-word | cuda | – | – | 0.8272 / 0.8370 | – |
| rk4-word | automatic | 0.0431 / 0.0457 | 0.1166 / 0.1419 | 0.8273 / 0.8367 | 0.6069 / 0.6106 |
| baoab | cpu1 | 1.0576 / 1.0589 | – | – | – |
| baoab | cpu4 | 0.3964 / 0.4040 | 1.0721 / 1.0833 | – | – |
| baoab | cuda | – | – | 0.9747 / 1.0323 | – |
| baoab | automatic | 0.0065 / 0.0067 | 0.0186 / 0.0215 | 0.9735 / 0.9784 | 0.3497 / 0.3529 |
| baoab-word | cpu1 | 1.0715 / 1.0729 | – | – | – |
| baoab-word | cpu4 | 0.4038 / 0.4080 | 1.0800 / 1.0885 | – | – |
| baoab-word | cuda | – | – | 1.0740 / 1.0744 | – |
| baoab-word | automatic | 0.0067 / 0.0071 | 0.0190 / 0.0224 | 1.0750 / 1.0782 | 0.3678 / 0.3841 |

## Wall time in milliseconds

Each column is the median over 19 fresh processes. Component medians can sum to a different value from the median total. Recurring time covers all steps and scheduled observations. The final column names the actual provider.

| Case | Request | Setup | Recurring | Completion | Total | Provider |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| word | native-cpu1 | 0.5840 | 166.7426 | 0.0111 | 167.3491 | cpu1 |
| word | native-cpu4 | 0.7245 | 64.7229 | 0.0143 | 65.5132 | cpu4 |
| word | native-cuda | 159.5385 | 0.4998 | 48.7840 | 208.5489 | cuda |
| word | native-mixed | 157.5016 | 5.4835 | 48.4490 | 211.7828 | mixed |
| word | staged-cpu1 | 0.9870 | 142.2287 | 0.3242 | 143.5343 | host |
| word | staged-cpu4 | 1.1464 | 53.8106 | 0.3332 | 55.3117 | rayon |
| word | staged-cuda | 161.4001 | 0.3150 | 48.4434 | 210.3340 | cuda-impulse |
| word | staged-automatic | 160.1968 | 0.3126 | 48.5390 | 209.7749 | cuda-impulse |
| real | native-cpu1 | 0.5841 | 226.4319 | 0.0125 | 226.9897 | cpu1 |
| real | native-cpu4 | 0.6968 | 87.8817 | 0.0149 | 88.6460 | cpu4 |
| real | native-cuda | 163.1354 | 0.8361 | 48.8248 | 212.2248 | cuda |
| real | native-mixed | 161.4791 | 7.4310 | 49.6090 | 219.4550 | mixed |
| real | staged-cpu1 | 0.9595 | 199.4702 | 0.3468 | 200.7701 | host |
| real | staged-cpu4 | 1.1318 | 74.8808 | 0.3457 | 76.3681 | rayon |
| real | staged-cuda | 162.1395 | 0.8394 | 49.6017 | 212.3064 | cuda-impulse |
| real | staged-automatic | 160.9928 | 0.8418 | 49.1279 | 210.8845 | cuda-impulse |
| bath | native-cpu1 | 0.5583 | 646.4000 | 0.0168 | 647.0209 | cpu1 |
| bath | native-cpu4 | 0.7130 | 245.8770 | 0.0189 | 246.6508 | cpu4 |
| bath | native-cuda | 169.7789 | 3.9945 | 48.2127 | 221.9753 | cuda |
| bath | native-mixed | 168.5049 | 10.5708 | 48.6065 | 227.3055 | mixed |
| bath | staged-cpu1 | 0.9954 | 587.4926 | 0.3670 | 588.7008 | host |
| bath | staged-cpu4 | 1.1522 | 221.2693 | 0.3761 | 222.7970 | rayon |
| bath | staged-cuda | 180.3180 | 3.9981 | 48.8504 | 233.4503 | cuda-bath |
| bath | staged-automatic | 179.7645 | 4.0011 | 49.8543 | 231.9700 | cuda-bath |
| bath-word | native-cpu1 | 0.5772 | 726.6681 | 0.0159 | 727.2991 | cpu1 |
| bath-word | native-cpu4 | 0.7093 | 275.6079 | 0.0194 | 276.2908 | cpu4 |
| bath-word | native-cuda | 175.3905 | 4.0584 | 48.8674 | 227.8270 | cuda |
| bath-word | native-mixed | 173.3829 | 11.7548 | 50.1843 | 235.3368 | mixed |
| bath-word | staged-cpu1 | 1.2833 | 691.1891 | 0.4267 | 692.8522 | host |
| bath-word | staged-cpu4 | 1.4417 | 266.3223 | 0.4315 | 268.1452 | rayon |
| bath-word | staged-cuda | 192.9497 | 4.0635 | 49.4734 | 247.3931 | cuda-bath-impulse |
| bath-word | staged-automatic | 185.9708 | 4.0667 | 48.4435 | 238.3706 | cuda-bath-impulse |
| rk4 | native-cpu1 | 0.6751 | 112.5452 | 0.0774 | 113.3116 | cpu1 |
| rk4 | native-cpu4 | 0.7765 | 47.0628 | 0.0708 | 47.9596 | cpu4 |
| rk4 | native-cuda | 157.8984 | 14.5448 | 49.3311 | 221.9680 | cuda |
| rk4 | native-mixed | 156.0975 | 13.9776 | 48.5264 | 219.2373 | mixed |
| rk4 | staged-cpu1 | 1.4554 | 110.6637 | 0.6725 | 112.8669 | host |
| rk4 | staged-cpu4 | 1.6073 | 42.1930 | 0.6593 | 44.4117 | rayon |
| rk4 | staged-cuda | 156.4051 | 10.1941 | 49.3891 | 215.0383 | cuda-rk4 |
| rk4 | staged-automatic | 153.9199 | 10.2089 | 49.2910 | 213.4106 | cuda-rk4 |
| rk4-word | native-cpu1 | 0.6564 | 271.2867 | 0.0819 | 272.0518 | cpu1 |
| rk4-word | native-cpu4 | 0.8237 | 107.2093 | 0.0812 | 107.9672 | cpu4 |
| rk4-word | native-cuda | 162.4735 | 14.8784 | 48.4803 | 226.0520 | cuda |
| rk4-word | native-mixed | 163.6713 | 19.5100 | 48.8345 | 232.8635 | mixed |
| rk4-word | staged-cpu1 | 1.7267 | 285.9572 | 0.7143 | 288.3629 | host |
| rk4-word | staged-cpu4 | 1.9256 | 106.5834 | 0.7330 | 109.4208 | rayon |
| rk4-word | staged-cuda | 163.6502 | 11.6689 | 48.5754 | 223.8622 | cuda-rk4-impulse |
| rk4-word | staged-automatic | 161.8488 | 11.6491 | 48.9469 | 222.1956 | cuda-rk4-impulse |
| baoab | native-cpu1 | 0.6559 | 911.6926 | 0.1278 | 912.5073 | cpu1 |
| baoab | native-cpu4 | 0.7954 | 343.2351 | 0.0928 | 344.0948 | cpu4 |
| baoab | native-cuda | 169.7201 | 6.0808 | 48.6383 | 229.3269 | cuda |
| baoab | native-mixed | 168.0037 | 17.0153 | 49.1825 | 233.9889 | mixed |
| baoab | staged-cpu1 | 1.4539 | 964.4739 | 0.7245 | 966.5684 | host |
| baoab | staged-cpu4 | 1.6029 | 366.3723 | 0.7201 | 368.7063 | rayon |
| baoab | staged-cuda | 172.0904 | 5.9214 | 48.4679 | 226.4477 | cuda-baoab |
| baoab | staged-automatic | 171.6200 | 5.9294 | 48.5611 | 225.8978 | cuda-baoab |
| baoab-word | native-cpu1 | 0.6172 | 992.8337 | 0.1365 | 993.5317 | cpu1 |
| baoab-word | native-cpu4 | 0.8152 | 373.5417 | 0.0925 | 374.4697 | cpu4 |
| baoab-word | native-cuda | 170.6409 | 6.1869 | 49.4357 | 226.9548 | cuda |
| baoab-word | native-mixed | 170.7508 | 18.2802 | 51.1000 | 241.1002 | mixed |
| baoab-word | staged-cpu1 | 1.7282 | 1063.8720 | 0.7934 | 1066.3891 | host |
| baoab-word | staged-cpu4 | 1.9033 | 401.2074 | 0.8007 | 403.9619 | rayon |
| baoab-word | staged-cuda | 175.9734 | 6.6448 | 50.8642 | 233.7114 | cuda-baoab-impulse |
| baoab-word | staged-automatic | 176.5221 | 6.6675 | 50.8596 | 233.6726 | cuda-baoab-impulse |
