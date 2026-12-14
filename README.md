# time-series-generation

Synthetic univariate time series generators for pretraining forecasting models, all behind
one interface.

```python
from generators import KernelSynth
from generators.kernel_synth import RBF, Periodic

gen = KernelSynth()
s = gen.generate(length=512, seed=7)          # same series every time for (512, 7)
s.values, s.params                            # the values, and the kernel that made them
gen.generate_from(RBF(10.0) + 0.5 * Periodic(24.0, 1.0) * RBF(200.0), 512, seed=7)  # your own kernel
gen.generate_many(100, length=(256, 2048), seed=0)   # series i = generate(length_i, (0, i))
gen.generate_frame(100, length=512, seed=0, freq="h")  # unique_id, ds, y
```

## The interface (`generators/base.py`)

A generator never holds a length; length is an argument, and nothing it draws depends on it.

| Method | |
|---|---|
| `generate(length, seed)` | One series, identical every time for the same (length, seed). |
| `generate_from(params, length, seed)` | The same, for a model you give it. `generate` is `generate_from(sample_params(...), length, seed)`. |
| `params_to_dict` / `params_from_dict` | Params as JSON-ready data, and back. |
| `param_schema()` | Every params class with its fields and types, e.g. to build input fields on a diagnostics page. |

A seed splits into a params stream and a noise stream, so re-simulating edited params with the
same seed keeps the same noise. A subclass implements `sample_params(rng)`, `simulate(params,
length, rng)` and `param_types`; `tests/test_interface.py` checks every generator in
`generators.REGISTRY` against the contract.

Params: KernelSynth's are the composed kernel (a tree of `Sum`, `Product`, `Scaled` and the
base kernels); Classical's are a `ClassicalModel`: a list of `Component` core equations
`u_t = intercept + sum_i ar_i u_{t-i} + noise_scale e_t` (sum |ar| < 1), a shared filter
`A(B)(1 - Phi B^s) y_t = u_t` (`shared_ar`, `seasonal_period`, `seasonal_coef`), a mixing scheme
(`Independent`, `Segments`, `Softmax`), a volatility model (`Constant`, `ARCH`, `GARCH`, `GJR`,
`TGARCH`, `StochVol`) and a jump model (`NoJumps`, `PoissonJumps`, `HawkesJumps`), wrapped in
`Dynamics` (the noise model or `Fractional(hurst)`, the units `level` and `scale`, 1 to 3
`Regime(reversion, scale, offset)` with a categorical `Dwell` when there are several, a TSI trend
and seasonal shapes for the target, a `Slope(sd, damping)` and an `Observation(map, gain, centre,
size, noise)`).

### Classical's dynamics (`generators/classical/dynamics.py`)

Per series: the driving noise eps_t (unit variance), then one forward recursion

    x_t = x_{t-1} + kappa_r (target_t - x_{t-1}) + v_t + scale s_r eps_t
    target_t = level + scale (offset_r + T(t) + S(t))
    v_t = (1 - damping) v_{t-1} + scale slope_sd eta_t
    y_t = g((x_t - level) / scale + observation noise)

with r the regime at step t. Read in noise sds: `level` and `scale` only set the units, so with
kappa = 1, no trend, no slope and the identity map the series is the noise model's own.

- **Driving noise**: the noise model's series standardized by its own mean and sd (80%), or
  fractional noise (20%, Hurst U(0.2, 0.95)): ARFIMA(0, d, 0) with d = H - 1/2, white noise
  through the fractional-differencing filter kept for 8192 lags and scaled to unit variance. Its
  correlations fall off as k^(2H - 2) like fractional Gaussian noise, and since each value only
  uses earlier draws the prefixes stay exact at any length (an exact FFT draw of fGn would change
  with the length asked for).
- **Reversion** kappa per regime: 1 (stationary, 40%), LogU(1e-4, 0.5) (mean reverting, 35%) or
  0 (random walk, 25%).
- **Regimes**: 1 (60%), 2 (30%) or 3 (10%). With several, each has its own kappa, a noise scale
  exp(N(0, 0.5)) and a target offset N(0, 2) sds; a regime lasts a whole dwell drawn from the
  categorical generator's laws (geometric, Weibull, Lomax; mean LogU(50, 2000) steps), then the
  chain moves to one of the others. The first regime is drawn by its share of time.
- **Target**: TSI's trend (flat 60%, spline 20%, RBF spline 20%) and 0 to 2 Fourier seasonal
  shapes (60%, 30%, 10%), in noise sds.
- **Slope** (15%): a wandering slope with sd LogU(1e-5, 1e-3) sds per step, damped in half the
  series (half-life LogU(100, 1e5) steps).
- **Start**: as though the level had already run 200 steps from its target.
- **Observation**: identity (55%), exp (25%), logistic (10%) or softplus (10%). The steepness is
  set from how far the latent moves in 1000 steps (its "span"), so exp moves the series by a
  factor of e^LogU(0.05, 1) per span and logistic or softplus bend over LogU(0.5, 4) spans; exp
  and softplus are scaled by LogU(0.1, 1000). Observation noise in 30% of series, LogU(0.05, 1)
  sds.

The reference is the exact mean and variance recursion of (x, v) with white noise and the
time-averaged regime, put through g (level g(mean), scale half the spread of g over mean +- sd).
`examples/classical_dynamics.py` draws one model per feature and a page of prior samples.

## Generators

| Name | What it is |
|---|---|
| `kernel_synth` | Stationary KernelSynth: a probabilistic grammar composes a Gaussian-process kernel from continuous priors, then one exact FFT draw. Length-agnostic: a prefix of a long sample is distributed like a short one. Priors fitted to fev. |
| `classical` | Stochastic dynamics around an econometric noise model. A latent level moves by x_t = x_{t-1} + kappa (target_t - x_{t-1}) + v_t + s eps_t and is observed through y = g(x) + noise. kappa runs from 1 (the noise itself, today's stationary series) through slow mean reversion (OU) to 0 (a random walk); the target is a level plus TSI's trend and Fourier seasonality; v_t is an optional wandering, possibly damped slope (local linear trend); 1 to 3 regimes switch kappa, the noise scale and the target, with the categorical generator's dwell laws; g is the identity, exp (geometric, price-like), logistic (a share in (0, 1)) or softplus (positive). The driving noise eps_t is either the mixture autoregressive model below, standardized, or long-memory fractional noise. The noise model is a mixture autoregressive model (Wong & Li 2000), after Nixtla SynForecast's `MARGenerator`: a regime-switching AR core passed through one shared stationary filter (AR and seasonal). Regimes chosen independently each step, by contiguous segments with their own mix, or by a softmax of the recent standardised values; shocks with constant, ARCH, GARCH, GJR, TGARCH or stochastic volatility; normal / t / Laplace innovations; jumps from a Poisson or a self-exciting Hawkes process, which enter like shocks and so die away through the AR filter. Prefix-exact; about 1 ms per 8192 points in a batch, one core (numba), 0.5 ms for the noise model alone. The noise model's priors are fitted to stationary economic and financial series (jumps by hand); the dynamics' priors are by hand. `Classical(STATIONARY)` turns the dynamics off and gives exactly the series the noise model gave before. |
| `tsi` | Trend + seasonality + irregular, after Nixtla SynForecast's `TSIGenerator`: a flat trend, a linear spline or its RBF-smoothed version (knots from t = 0 for as long as the series runs, at gaps of G U(0.5, 1.5) steps with G = 1024 / LogU(1, 1024), and an independent slope per knot on a time scale of its own), 0-3 random Fourier seasonal shapes (period within about 10% of a calendar or trading-day bar period, up to 10 harmonics with random coefficients, zero mean), and noise from the shared shock models (normal / t / Laplace, optional clustered volatility and AR(1), and Poisson or Hawkes jumps as one-step outliers), combined additively or multiplicatively (additive in logs, so positive). Everything is defined per step rather than relative to the series' length, so prefixes are exact. About 0.9 ms per 8192 points in a batch, one core. Not yet fitted. |
| `categorical` | A chain of labelled states and the numeric series they drive, both returned. Each step the chain decides whether to leave (a dwell law per state: geometric, Weibull or heavy-tailed Lomax) and then where to, by a matrix drawn from one of 11 families: monotone in distance (its own profile up and down, so P(i -> j) never increases with the distance on either side at any step, staying included), asymmetric (jumps up, one level down), mean reverting (Rouwenhorst or Tauchen), birth-death (tridiagonal, reflecting), embeddable e^{Q dt} with an absorbing state (ratings to default), lifecycle (upper-Hessenberg with churn), degradation (upper-triangular, absorbing or repaired), reversible gravity, periodic, circulant, or nominal random costs. A quarter of series from the families that set their own diagonal are that matrix exactly (geometric dwells, no extras); otherwise the matrix drifts (OU in logs), and transitions can follow seasonal cycles, momentum (moves run on; unordered: routines repeat), feedback from the numeric series and jumps in it (Poisson or Hawkes events that switch states). Each state shifts the numeric series' level and noise. Labels from a library of 16 schemas (credit ratings, machine status, sleep stages, market sessions, ...) with matching effects, or neutral or shuffled names. Prefix-exact; about 1 ms per 8192 points in a batch, one core. Priors by hand. |
| `event_pulses` | Events and pulses (shot noise): a baseline plus one or two trains of shaped pulses, y_t = scale (b_t + sum_k a_k h((t - tau_k) / w_k)). Event times are periodic (a metronome with optional jitter and subdivided beats that fire with probability `fill`: rhythms), Poisson, Hawkes (bursts, counted per step as the shared jumps are) or a renewal process with gamma or Weibull gaps (lumpy demand). Each pulse is a one-step spike, a box, a triangle, a fast rise with an exponential decay, a Gaussian bump, a ramp that resets at the next event (sawtooth) or a step (level shifts). Amplitudes are a size times a constant, log-normal, AR(1)-over-events, trending or cyclical factor, with a random sign. The baseline is none (intermittent demand, clicks) or a slow, quiet TSI series. Prefix-exact; about 0.55 ms per 8192 points in a batch, one core. Priors by hand. |
| `attractors` | Classic nonlinear dynamical systems with random settings, after Gilpin's dysts (2021) and Panda (Lai et al. 2025): chaos (Lorenz, Rossler, Chua, Thomas, Halvorsen, Lorenz-96), relaxation cycles, spikes and bursts (Van der Pol, FitzHugh-Nagumo, Hindmarsh-Rose, Brusselator), a driven Duffing spring, populations and epidemics (Lotka-Volterra, four competing species, seasonal SEIR) and delayed feedback (Mackey-Glass). Coefficients are the textbook ones times a log-normal jitter; each draw is run past its transient without noise and kept only if it stays bounded and keeps moving (fixed points and escapes are redrawn), so series start on the attractor. The readout is one coordinate or random weights on all of them, sampled so a cycle spans 10 to 2000 points, plus measurement noise; 20% of series are driven by a TSI series pushing one equation (Panda's skew-product). RK4 in numba, compiled once per system. Prefix-exact; about 3 ms per 8192 points in a batch, one core. Priors by hand. |

Jumps (`generators/shocks.py`, shared by Classical and TSI) are an additive term J_t: N_t jumps
at step t, each of size scale * sign * |z| (z a unit-variance Laplace, t or normal draw, so scale
is the root mean square size in shock sds; upward with probability `up`). `PoissonJumps` has
N_t ~ Poisson(rate); `HawkesJumps` is a discrete-time Hawkes process, N_t ~ Poisson(lam_t) with
lam_{t+1} = baseline + e^-decay (lam_t - baseline) + branching (1 - e^-decay) N_t, so each jump
triggers `branching` more on average and jumps cluster. Counts and sizes have streams of their
own, so prefixes stay exact. Prior, by hand: 60% none, 20% Poisson (rate LogU(0.001, 0.02) per
step), 20% Hawkes (baseline LogU(0.0005, 0.005), branching U(0.3, 0.9), half-life LogU(2, 50)
steps); sizes LogU(3, 10) sds, Laplace or t (df 3-6), upward with probability U(0.25, 0.75).

### Categorical series (`generators/categorical/`)

```python
from generators import Categorical

gen = Categorical()
s = gen.generate(2000, seed=3)      # a CategoricalSeries
s.states, s.labels, s.values        # state ids, their names, and the numeric series they drive
gen.generate_frame(10, 512, seed=0) # unique_id, ds, y, state, label
```

`values` is the numeric series, so the interface and `generate_frame` work unchanged, and
`CategoricalSeries` (a `Series`) adds `states`; `labels` reads names from `params.labels`. A
`CategoricalModel` holds the labels and domain, how names were chosen (meaningful, neutral,
shuffled), the moves (`Moves(family, weights, pull, home)`: where the chain goes from each state,
zeros never happen and a row of zeros is absorbing), the `Dwell` law, a
`Drift`, `Season`s, `Momentum`, the `feedback` and `events` `Link`s, and the `Numeric` series
(per-state `Effect`s: level in noise sds, noise multiple, half-life; Fourier seasonality; noise
and jumps as in TSI). Feedback and events act one step later, so y_{t-1}, J_{t-1} -> s_t -> y_t is
a causal loop with known coefficients. Schemas are in `schemas.py`; pass `schemas=` to use your own.

The matrix families are in `families.py` (`FAMILIES`), each a function that builds a stochastic
matrix P from its own settings (by hand, `families.PRIOR`); ordered series draw from the ordered
ones. The chain goes from i to j in proportion to P_ij, and a family that sets its diagonal also
sets each state's mean dwell, in proportion to 1 / (1 - P_ii): with geometric dwells at the
family's own time scale the chain is P, and at another time scale c it is I + c (P - I), which
keeps P's zeros, absorbing states, stationary distribution and detailed balance. The extras
(drift, pushes, seasons, feedback, events) move the weights but never create a move P rules out.
`examples/categorical_families.py` draws a page per family.

| family | ordered | shape |
|---|---|---|
| `monotone` | yes | P(i -> j) non-increasing with distance on each side, its own profile up and down |
| `asymmetric` | yes | jumps of any size up, one level at a time down (fast into a crisis, slow back) |
| `mean_reverting` | yes | Rouwenhorst or Tauchen discretised AR(1): sticky, pulled back to the middle |
| `birth_death` | yes | tridiagonal, one level a step, reflecting at both ends |
| `embeddable` | yes | e^{Q dt}: multi-notch moves, jumps to the absorbing last state from anywhere |
| `lifecycle` | yes | one tier up or down, or straight to the last state (churn): absorbing, or sticky with a way back |
| `degradation` | yes | forward only toward the last state (failure): absorbing, or repaired to the first |
| `gravity` | no | P_ij proportional to pi_j e^{-d(i, j)}: reversible |
| `periodic` | no | classes of states in a cycle, each move to the next class (zero diagonal blocks) |
| `circulant` | no | P_ij = c_{(j - i) mod K}: circular, uniform stationary distribution |
| `nominal` | no | random costs, some moves rare |

### Events and pulses (`generators/event_pulses/`)

```python
from generators import EventPulses
from generators.event_pulses import Amplitude, EventPulsesModel, Pulse, Timing, Train

gen = EventPulses()
gen.generate(2000, seed=3).params    # EventPulses(triangle @ hawkes 34.2, ar; base rbf gap 657)
rhythm = Train(Timing("periodic", 12.0, subdivisions=4, fill=0.3), Pulse("decay", 2.0, attack=0.3), Amplitude(1.0))
gen.generate_from(EventPulsesModel((rhythm,)), 600, seed=0)
```

An `EventPulsesModel` is one or two `Train`s, each a `Timing` (when), a `Pulse` (the shape h and
its width) and an `Amplitude` (how big), on an optional `TSIModel` baseline, times `scale`. Each
timing's `mean_gap` is the mean number of steps between events, whatever its kind. Events are
drawn in time order from streams of the series' key, starting far enough before t = 0 that pulses
already under way are there (a decay's tail, a sawtooth's ramp), and bumps, which reach back
before their event, look past the end; so prefixes are exact. The reference adds the pulses' mean
and variance to the baseline's by Campbell's theorem (exact for Poisson times; steps' part grows
with t). Prior, by hand (`generators/event_pulses/generator.py`): one train 70%, two 30%; timing
periodic 30%, Poisson 25%, Hawkes 20%, renewal 25%, mean gap LogU(2, 500) steps; shapes spike
25%, decay 20%, bump 15%, box, triangle, sawtooth and step 10% each, widths LogU(0.05, 1) of the
mean gap; steps rarer (mean gap LogU(50, 2000)) and two-sided; sizes LogU(0.5, 5); baseline 60%.
Samples: `examples/event_pulses.py` (`event_pulses*.png`).

### Attractors (`generators/attractors/`)

```python
import dataclasses
import numpy as np
from generators import Attractors

gen = Attractors()
gen.generate(2000, seed=5).params    # Attractors(van_der_pol; 33 samples per cycle; readout mixed; noise 0.025 sd)
model = gen.sample_params(np.random.default_rng(0))
gen.settle(dataclasses.replace(model, coefficients=...))   # re-settle edited coefficients
```

An `AttractorModel` is a system (a name in `systems.NAMES`), its coefficients, readout weights on
its observed coordinates, a sample step `dt` in the system's own time, a noise sd, an optional
`Forcing` (a generator's params, the equation it drives and a gain) and `Settled`: the state the
draw ended in after its noise-free settling run (where the series starts), that run's readout
mean and sd (the reference) and period (the mean time between upward crossings of the mean). A
draw is kept when it stays finite, keeps crossing its mean, and its spread holds steady across the
window; otherwise it is redrawn, up to 12 times, the last at the textbook settings. Each system's
equations, defaults, jitter spread, RK4 step and settling times are in `systems.py`; Duffing and
SEIR carry their periodic drive as a phase oscillator so every system is autonomous, and
Mackey-Glass keeps its delay history on a grid of 64 steps per delay. Prior, by hand
(`generators/attractors/generator.py`): systems equally likely; coefficients times
exp(spread U(0, 1) N(0, 1)); readout one coordinate or normal weights over coordinates divided by
their sd, half each; LogU(10, 2000) samples per cycle; noise LogU(0.001, 0.2) readout sds; forcing
20% of series, pushing one observed coordinate's rate by LogU(0.1, 5) of its sd per period for each
sd of a standardised TSI series. The state is held within twice the largest coordinate seen while
settling, so a strong push can't blow it up. Samples: `examples/attractors.py` (`attractors*.png`).

## Training batches (`generators/batch.py`)

```python
from generators import Categorical, Classical, KernelSynth, TSI
from generators.augment import Missingness
from generators.batch import BatchSampler, Source

sampler = BatchSampler({"kernel_synth": KernelSynth(), "classical": Classical(), "tsi": TSI(),
                        "categorical": Source(Categorical(), weight=0.5, steps=(Missingness(),))},
                       batch_size=512, length=8192)
batch = sampler.sample(seed)          # or: for batch in sampler.batches(seed): ...
batch.values, batch.observed          # (512, 8192) float64 and bool
batch.params(i)                       # row i's model, as the generator's params object
```

Each generator gets floor(weight x batch size) rows and the leftover rows are drawn by weight.
It draws all its models at once (`sample_table`: params as padded arrays, sampled with a few
vectorised draws) and simulates them all at once (`simulate_table`: one compiled numba loop over
the rows, in parallel threads); the rows land in shuffled places. Every row has a random stream of
its own (a 64-bit key from the batch seed; `generators/rand.py`), so a row's path depends only on
its model and key, and prefixes stay exact (KernelSynth's FFT draw aside). Each generator's
`simulate` runs the same compiled loop on a table of one row, so there is one implementation.
Generators without tables go one row at a time.

Augmentation steps run step by step, each over all the rows of a source (`Step.sample_rows`,
`Step.apply_rows`). A step's noise is a `Noise`: a 64-bit key for compiled streams of uniforms,
so a row's noise costs nothing to set up (no numpy generator per row and step). Events (spikes,
breaks, fault runs, random gaps) skip ahead to the next event, one draw per event. By default a
step loops over its rows in Python; where rows are faster together the step overrides
`apply_rows`, and its per-series `apply` is `apply_rows` on one row: `StateGaps` runs every row's
chain in one parallel compiled loop (the categorical kernel, states only) and `Clip` every row's
running quantiles. In a batch, `StateGaps` always runs a chain of its own, since a categorical
row's own states aren't kept.

Speed at 512 x 8192, the six generators mixed equally, on a 4-core cloud machine
(`examples/batch_timing.py`; "5 steps" is spikes, level_shift, stuck, clip and missingness, all on
every row):

| | no steps | spikes + missingness | 5 steps |
|---|---|---|---|
| 1 thread | 596 ms (1.7/s) | 791 ms (1.3/s) | 1040 ms (1.0/s) |
| 4 threads | 278 ms (3.6/s) | 425 ms (2.4/s) | 555 ms (1.8/s) |
| 4 processes, 1 thread each (as data-loader workers) | 6.5/s | 5.4/s | 4.1/s |

One core per batch: Attractors about 3.2 ms per row (most of it the RK4 steps of series sampled
at few points per cycle; Hindmarsh-Rose and SEIR are the slowest), Categorical, Classical and TSI
about 0.9 ms, EventPulses 0.6 ms, KernelSynth about 0.4 ms. Timings
on this shared machine vary by about 20% from run to run. Spikes and missingness add about 0.3 ms per row, the five steps about 1 ms; the costliest
parts are Clip's running quantiles (about 0.8 ms per quantile bound) and StateGaps' chains, which
run in parallel threads, and the rest is Python per row.

## Augmentations (`generators/augment/`)

Steps that transform a finished series, applicable to any generator. Which generator gets which
steps, in what order and how often is left open: there is no routing or default list yet.

```python
from generators import TSI
from generators.augment import Augmented, Clip, Quantize, Missingness

gen = Augmented(TSI(), [Clip(), Quantize(), Missingness()])   # applies the steps in order; still a Generator
s = gen.generate(512, seed=7)
s.values, s.observed          # values, and False where missing (values stay finite, never NaN)
s.base                        # the series before the steps: exactly TSI().generate(n, 7), e.g. with states
s.params.steps                # each step's settings for this series, e.g. ClipSettings(lower=Bound(...))
```

A step (`core.Step`) works like a generator: `sample_params(rng)` draws this series' settings (a
frozen dataclass with `check()`, round-tripping through `params_to_dict`), and
`apply(settings, track, rng, context)` transforms a `Track`: the values, the observed mask, and
a reference (level and scale per step) that sizes and thresholds are measured in. The reference
starts as the generator's own (`Generator.reference(params, length)`: the model's level and
spread, worked out from its params; the trend for TSI, the stationary mean and sd for
Classical) and each step carries it along, so nothing is ever measured on the finished series
and settings mean the same at any length. A generator with no reference falls back to causal
running statistics. Base params and path come from the seed's usual streams, each step's settings
and noise from streams of their own, so the base series is unchanged and adding a step at the
end leaves the others as they were. Priors are by hand; pass `prior=` to a step to override them.

| Step | What it does | Prior (by hand) |
|---|---|---|
| `Spikes` | one-step outliers, scale_t * size * sign * Laplace | rate LogU(0.001, 0.02), size LogU(3, 10) sd, up U(0.25, 0.75) |
| `Flip` | mirror around the model's level (or y -> -y) | around the level |
| `Clip` | floor and / or ceiling, hard or soft (saturating over softness * scale); threshold at level + k sd, a causal running quantile, or a fixed value (a floor at 0 gives exact zeros) | floor 40%, ceiling 30%, both 30%; k U(-2, 0.5) / U(-0.5, 2), quantile U(0.02, 0.4) / U(0.6, 0.98) over LogU(32, 512) steps, or 0; 30% soft |
| `Quantize` | round to a grid of step * scale(0), plainly or at random (up with probability equal to the remainder) | step LogU(0.005, 1) sd, 50% random |
| `Reverse` | time reversal | |
| `Mix` | TSMixup: a Dirichlet-weighted blend with 1-2 more series, each scaled by its reference | 2 series 70%, 3 30%; Dirichlet(1.5); same generator |
| `Stretch` | resample by a factor (linear interpolation) | LogU(0.25, 4) |
| `Aggregate` | sums or means of blocks | block LogU(2, 24), sum or mean |
| `Warp` | monotone map of (y - level(0)) / scale(0): inverse Box-Cox (positive, skewed) or sinh-arcsinh (skew, tails) | 60% Box-Cox (40% of them exp), 40% sinh-arcsinh |
| `Stuck` | runs frozen at the last value | rate LogU(1e-4, 5e-3), mean run LogU(3, 100) |
| `Dropout` | runs at 0 (still observed) | rate LogU(1e-4, 5e-3), mean run LogU(1, 30) |
| `LevelShift` | permanent breaks, additive (size * scale_t) or multiplicative | rate LogU(2e-4, 5e-3); 70% add LogU(0.5, 5) sd, 30% log ratio LogU(0.05, 0.7) |
| `Smooth` | trailing moving average or first-order lag | window LogU(2, 12) or half-life LogU(0.5, 10) |

Every step but `Reverse` keeps prefixes exact when the generator does (Classical, TSI,
Categorical): the first n values of an augmented long series are the augmented series of length
n (tested). `Reverse` can't, and also turns causes into effects, so it suits neither
prefix-based training nor the categorical generator's linked series. `Stretch` and `Aggregate`
change the number of steps, so the base series is generated as long as they need.
`examples/augmentations.py` draws each step before and after (`examples/augmentations.png`).

Speed: most steps take well under 0.1 ms on 2048 points and about 0.2-1.5 ms on 100k (one or
two vectorised passes; events such as spikes, breaks and fault runs skip ahead from one event to
the next, a geometric gap and a size per event). The exceptions are `Mix`, which costs as much as generating its extra
series; `Aggregate`, whose input is `block` times longer; and `Clip` with a running quantile,
which keeps a sorted window (up to ~11 ms per 100k points at a 512-step window; windows over
1024 switch to an O(n log n) Fenwick tree). `examples/augmentation_timing.py` prints the numbers.

### Missingness (`generators/augment/missingness.py`)

Steps that only mark values unobserved (`observed = False`, values left in place, never NaN), one
per cause, plus `Missingness`, which turns each cause on or off per series and adds up their gaps.
Thresholds come from the model's reference, never the finished series, and every cause keeps
prefixes exact. The old `Missing` step (geometric runs from a rate) is replaced by the chain below;
its settings are now `MissingSettings(observed, missing, law, shape, max_gap)`.

| Step | Cause | Prior (by hand) |
|---|---|---|
| `RandomMissing` | each point drops with a fixed chance (completely at random) | rate LogU(0.002, 0.2) |
| `Missing` | stretches from a two-state chain, observed <-> missing, using the categorical generator's dwell laws: observed stretches geometric, gaps geometric, Weibull or Lomax with a short mean, optionally cut at `max_gap` | observed LogU(30, 3000), gaps LogU(1.5, 50) steps; Lomax 50% (tail U(1.2, 2.5)), Weibull 25% (shape U(0.4, 0.9)), geometric 25%; cut at LogU(3, 30) x mean half the time |
| `ScheduledGaps` | a window every period, or every k-th step: nights, weekends, market closures, duty cycles | 9 patterns (every k-th, hourly nights / weekends / both, daily weekends, minute and hourly market hours, 15-minute nights, generic shifts); random phase; 20% keep U(0.02, 0.3) of windows |
| `StateGaps` | gaps while another variable is in some states: the lowest-level states (off, fault, offline), the highest, or the shortest-lived; the series' own states when it is categorical, else a categorical chain of its own | lowest 60%, shortest 25%, highest 15%; 1 state (25%: 2); always 60%, else prob U(0.5, 1); own states 70% |
| `ValueGaps` | gaps where the value is past level + z sd (missing not at random): out of range above, small values unrecorded below; hard or soft | above / below 50 / 50, z U(0.5, 2.5); prob 1 for 70%; soft 50% over LogU(0.05, 1) sd |
| `LateStart` | nothing observed before a start step | start LogU(5, 1000) steps |
| `ReportingRate` | every k-th step reported before a change step, every step (or every j-th) after; the value at the step or the stride's mean | coarse LogU(2, 30), fine 1 (75%); change LogU(20, 2000); 20% the other way; 40% means |
| `Missingness` | several causes at once, each on with its own chance | value 15%, state 10%, scheduled 15%, stretches 40%, random 30%, reporting 10%, late start 20% |

Each cause has a stream of its own inside `Missingness`, so turning one on leaves the others'
settings and draws as they were; sub-priors go under the cause's name
(`Missingness({"missing": {"observed": (100, 1000)}})`). Speed: under 1.5 ms per 100k points
for every cause but `StateGaps`, which runs a categorical chain when the series has no states of
its own (median ~55 ms per 100k; its prior turns the chain's feedback and events off so only the
states are simulated). `examples/missingness.py` draws each cause (`examples/missingness.png`).

## Evaluation (`evaluation/`)

Two real corpora, each scored by the distance between real and synthetic feature distributions
(`score.py`; lower is better, held out on fresh seeds).

- **fev** — the fev_bench tasks a stationary GP can model (energy, weather, traffic, ...).
- **econ** — ~970 stationary economic and financial series: FRED-MD/QD (transformed to
  stationarity with McCracken & Ng's codes), M4 Finance and Macro (log-differences), and FRED
  daily markets (log returns of indices, FX, oil; differences of yields, spreads, VIX). Sources
  are weighted equally. Adds volatility clustering and tail weight to the features.

```bash
python -m evaluation.fev                              # download fev_bench (~650 MB), extract training splits
python -m evaluation.screen                           # which fev tasks a stationary GP can model
python -m evaluation.econ                             # download the econ corpus (~60 MB)
python -m evaluation.compare kernel_synth --plot      # fev: feature quantiles, held-out loss, plot
python -m evaluation.compare classical --corpus econ --plot  # econ: the same for Classical's noise model
python -m generators.kernel_synth.fit_fev             # refit KernelSynth's priors
python -m generators.classical.fit_econ                     # refit Classical's noise-model priors (dynamics off)
```

## Development

```bash
uv sync --extra dev   # or: uv pip install -e ".[dev,eval]"
uv run pytest
```
