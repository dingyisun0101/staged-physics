# W03 · Fixed statistical checks for the open chain

## Question and fixed model

Do the public stochastic transitions reproduce their predicted long-time statistics, including the known effect of discretization? Use the [declared dynamics and phase order](../../docs/STOCHASTIC.md), binary64 and reduced units. Start 256 sites at rest with zero displacement. Each mass, tether stiffness and coupling equals one. There is no spring outside either end. Use relaxation rate 1/2, thermal energy 2, and step h = 1/64 unless specified. The conservative acceleration is minus displacement plus the two inward differences, omitting missing bonds. For every bath step apply the multiplier $a=\exp(-h/2)$ and add $\sqrt{2(1-a^2)}Z$ independently at each site. Use the stable expm1 form in the implementation. The ideal reference assumes independent standard Gaussian innovations.

A signed impulse adds $s=1/32$ to velocity when bit 63 of word zero is set and subtracts s otherwise. A real impulse adds $s(2U-1)$ with binary64 uniform draw zero. Apply any impulse after the full interval. The observation follows all updates. Scale is per event and fixed across steps. These are driven controls. A thermostat with an extra independent energy source has a different stationary law. An unthermostatted random walk has no finite equilibrium variance. The RK4 control is a finite-time check only.

| Case name | Evolution | h | Quantity tested |
| --- | --- | --- | --- |
| bath | Isolated bath | 1/64 | Thermal velocity |
| baoab | Full B–A–O–A–B step | 1/64 | Harmonic equilibrium |
| quarter | Same splitting | 1/4 | Finite-step bias |
| half | Same splitting | 1/2 | Finite-step bias |
| bath-word | Isolated bath then signed impulse | 1/64 | Driven stationary moments |
| baoab-word | BAOAB then signed impulse | 1/64 | Driven stationary moments |
| word | Signed impulse | 1/64 | Random-walk growth |
| real | Real impulse | 1/64 | Random-walk growth |
| rk4-word | Classical RK4 then signed impulse | 1/64 | Driven finite-time moments |

Use the exact case names above, independent streams numbered from zero within each case, root 7303 and IndexedSplitMix64 v1. Purpose names are w03.heat and w03.jump. The first event numbers are 11 and 23 respectively. Every active mechanism advances once per step, using logical site i and component zero. The normal uses the registered binary64 Box–Muller transform with draws zero and one. Use CPU and required CUDA separately on corresponding coordinates. They share seeds and are never pooled as independent evidence. Compare impulse-only and RK4-with-impulse statistics exactly across providers. Thermal transforms may round differently. Compare each independently with theory and require corresponding normalized aggregate means within $10^{-9}$. Reject a wrong provider, counter, missing sample or nonfinite value.

## Independent reference

For chain mode $k=0,\ldots,255$ use the orthonormal open-chain cosine basis
$e_{ki}=\sqrt{(2-\delta_{k0})/N}\cos[\pi k(i+1/2)/N]$.
The stiffness eigenvalue is $\lambda_k=3-2\cos(\pi k/N)$, hence $1\le\lambda_k<5$. Define $X=\sqrt{\lambda_k/2}\,e_k^Tq$ and $Y=e_k^Tv/\sqrt{2}$. For isolated updates use site velocity divided by $\sqrt{2}$ and omit position. At continuous thermal equilibrium the means are zero, both second moments are one and the cross moment is zero.

Let $d=h\sqrt{\lambda_k}/2$ and $r=1-d^2$. In these coordinates, multiplying the five exact substep matrices gives

$$
M=\begin{pmatrix}1-(1+a)d^2&(1+a)d\\-(1+a)dr&a-(1+a)d^2\end{pmatrix},
\qquad g=\sqrt{1-a^2}(d,r)^T .
$$

The covariance obeys $C'=MCM^T+gg^T$. Substitution verifies $C_*=\mathrm{diag}(1,r)$. Here $d<1$ and $0<a<1$. The determinant a and trace $(1+a)(1-2d^2)$ satisfy $1-\det M>0$ and $1+\det M>|\mathrm{tr}\,M|$, so both roots lie inside the unit disk. Thus the stable harmonic method preserves the displacement distribution while depressing full-step velocity variance by $h^2\lambda_k/4$. See also [Leimkuhler and Matthews, Section III](https://arxiv.org/pdf/1304.3269). Halving h divides that deficit by four. The fine-step deficit is far below the resolution of the ensemble. Report it from the formula. Use the coarse steps to test its sign and magnitude empirically.

For the isolated bath use $M=a$ and $g=\sqrt{1-a^2}$. Add $s^2/2$ to the velocity innovation variance for a signed impulse. Test the resulting covariance without assuming a Gaussian distribution for the driven process. Obtain the stationary covariance by doubling the length of the covariance sum from zero. Verify the stationary equation and the pure thermal analytic solution to $10^{-11}$ in each entry. Check the residual covariance from the zero start, $M^{64/h}C_*(M^{64/h})^T$, below $10^{-11}$ in every entry. Check the maximum absolute row sum of $M^{16/h}$ below 0.05. Compute the one-unit lag product as the corresponding diagonal entry of $M^{1/h}C_*$.

For finite-time controls at step n, replace the denominator $\sqrt{2}$ in X and Y by $s\sqrt{n}$ for word, $s\sqrt{n/3}$ for real and $s\sqrt{n/2}$ for rk4-word. For each random walk the reference second moment is one in these units. The exact grid uniform has mean offset $-s\,2^{-53}$ per impulse and variance $s^2(1-2^{-106})/3$ per impulse. Omitting this offset changes the normalized mean by less than $5\times10^{-15}$ here. For RK4, put $u=h\sqrt{\lambda_k}$, $p=1-u^2/2+u^4/24$, $b=u-u^3/6$. Sum the n velocity innovation covariances from zero under the map with rows $(p,b)$ and $(-b,p)$ and per-step scaled velocity variance $2/n$.

## Sampling and fixed decisions

For each thermal case use 16 independent trajectories. Discard the first 64 physical time units. Observe at times $64+16j$, $j=0,\ldots,63$, with a second read at each of those times plus one unit for lag products. The final time is 1073. Split the 64 base observations into consecutive halves. For finite controls use 512 independent trajectories in 16 consecutive groups of 32, observing the same trajectories at steps 256 and 512. These two times are separate tests. Report the mean and its estimated standard error across the 16 independent units (sample standard deviation divided by four). Preserve within-trajectory dependence by reducing each entire trajectory or group before estimating uncertainty. Modes, sites, time points and matching device runs do not count as separate replicates.

Average equally over the sites of isolated cases. For chains separately average modes 0–127 and 128–255. Compute uncentered first and second moments, XY, thermal one-unit lag products, and fourth moments for undriven thermal cases. For a centered Gaussian the fourth moment is three times the square of each mode's variance. Average the predictions over the same band after this calculation. In each thermal case also compare early and late second moments for evidence of drift.

Use these absolute tolerances in normalized units on each provider. All must pass separately. They are fixed regression limits, not simultaneous confidence intervals. Each thermal band has 131,072 base values. For independent unit Gaussians the second-moment sampling scale would be $\sqrt{2/131072}=0.00391$ and the fourth-moment scale $\sqrt{96/131072}=0.0271$. The limits allow roughly six such scales, including small residual serial dependence. The finite controls have at least 65,536 values per band per time. Use replicate uncertainty to reveal excess variability.

| Quantity | Stationary absolute limit | Finite absolute limit |
| --- | ---: | ---: |
| First moment and XY | 0.018 | 0.025 |
| Second moment | 0.025 | 0.035 |
| One-unit lag product | 0.025 | — |
| Fourth moment of undriven thermal coordinates | 0.18 | — |
| Difference of early and late second moments | 0.055 | — |

Additionally require the upper-band velocity second moment to fall below 0.96 at h = 1/4 and below 0.80 at h = 1/2. Require the fine-step velocity second moment to exceed 0.97 in both bands. Require a positive excess of at least 0.01 above the undriven theoretical velocity moment for each stationary driven case and band. These controls distinguish the kinetic bias and energy input from a generic near-unit result.

Run this fixed regression once per provider, sequentially under the existing 30% CPU and memory ceiling. Budget under two billion site steps per provider, under 256 MiB of field output per provider and no timing gate. Retain per-replicate or per-group sufficient statistics with the source revision, exact build, environment and digests. Stop on execution or provenance errors. Preserve a failed statistical result. No seed search, additional samples, trimming or revised tolerances after observation. A repeat requires a documented correction. This is a fixed verification of the declared linear model and specific sampled observables. It cannot establish equilibrium for arbitrary forces, all random generators or trajectories of arbitrary duration.
