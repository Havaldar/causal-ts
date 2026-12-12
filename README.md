# time-series-generation

Synthetic univariate time series generators for pretraining forecasting models, all behind
one interface.

```python
from generators import KernelSynth

gen = KernelSynth()
series = gen.generate(100, length=(256, 2048), seed=0)   # list[Series]; .values, .params
df = gen.generate_frame(100, length=512, seed=0, freq="h")  # unique_id, ds, y
```

## The interface (`generators/base.py`)

A generator subclasses `Generator` and implements one method:

```python
def sample(self, length: int, rng: np.random.Generator) -> Series
```

returning exactly `length` finite float64 values, drawing all randomness from `rng`, and
never mutating its own configuration. `generate` and `generate_frame` are shared: series
`i` is seeded by `(seed, i)` alone, so runs reproduce and can be split across workers.
`tests/test_interface.py` checks every generator in `generators.REGISTRY` against this.

## Generators

| Name | What it is |
|---|---|
| `kernel_synth` | Stationary KernelSynth: a probabilistic grammar composes a Gaussian-process kernel from continuous priors, then one exact FFT draw. Length-agnostic: a prefix of a long sample is distributed like a short one. Priors fitted to fev. |
| `mar` | Mixture autoregressive (Wong & Li 2000), after Nixtla SynForecast's `MARGenerator`: per-step regime switching between stationary AR components, optional seasonal factor, normal / t / Laplace innovations. Mixture checked second-order stationary. Nixtla's defaults, not yet fitted. |

## Evaluation against fev (`evaluation/`)

```bash
python -m evaluation.fev                         # download fev_bench (~650 MB), extract training splits
python -m evaluation.screen                      # which tasks a stationary GP can model
python -m evaluation.compare kernel_synth --plot # feature quantiles, held-out loss, real vs synthetic plot
python -m generators.kernel_synth.fit_fev        # refit KernelSynth's priors
```

## Development

```bash
uv sync --extra dev   # or: uv pip install -e ".[dev,eval]"
uv run pytest
```
