# Spike sources

```@meta
CurrentModule = SNNModels
```

Populations that produce spikes for connections (unlike [stimuli](stimuli.md), which write into
a population directly), and the relay population `Identity`. None of them has a literature reference.

| Model | Integration |
|:------|:------------|
| `PoissonPopulation` | one Bernoulli trial per neuron and step, probability ``\nu\,dt`` |
| `VariablePoisson` | forward Euler for ``\eta`` and ``\rho``; one Bernoulli trial per neuron and step, probability ``\nu\,dt/N`` |
| `InhomogeneousPoisson` | forward Euler for ``\eta_i`` and ``\rho_i``; Bernoulli trial of probability ``1 - e^{-\nu_i dt}`` |
| `Identity` | none: fires in the step after it receives input |

The Bernoulli trials draw one random number per spike (geometric skipping for a common rate, thinning for per-neuron rates); when
the largest per-step probability reaches 3 %, every neuron is tested with one uniform number.

## Poisson population: `PoissonPopulation`

!!! note "Name"
    The type is `PoissonPopulation`. `SNN.Poisson` is an alias of the same type (silent, not exported); the bare name `Poisson`
    is not exported, so it does not clash with `Distributions.Poisson`.

In each step neuron ``i`` fires with probability

```math
P(\text{spike}) = \nu_i\, dt ,
```

with ``\nu_i`` set by the parameter type (`PoissonParameter(rate)` picks one):

| Parameter type | Field | Default | Meaning |
|:---------------|:------|:--------|:--------|
| `PoissonHomoParameter` | `rate` | `1Hz` | same rate for all neurons |
| `PoissonHetParameter` | `rate` | `1Hz` (must be a vector of length `N`) | one rate per neuron |


```julia
using SpikingNeuralNetworks
SNN.@load_units
P  = SNN.PoissonPopulation(N = 100, param = SNN.PoissonParameter(10Hz))
Ph = SNN.Population(SNN.PoissonParameter(collect(range(1Hz, 50Hz, length = 100))); N = 100)
SNN.monitor!([P, Ph], [:fire])
SNN.sim!([P, Ph]; duration = 1s)
```

!!! note "Implementation note"
    ``P = \nu\,dt`` is the Bernoulli approximation of a Poisson process, accurate for ``\nu\,dt \ll 1``; `InhomogeneousPoisson` uses
    ``1 - e^{-\nu dt}``.

## Population with a shared fluctuating rate: `VariablePoisson`

One filtered noise ``\eta`` (``\xi_t`` uniform in ``[-0.5, 0.5]``) modulates the total rate ``\nu``;
each neuron fires with probability ``\nu\, dt / N``:

```math
\begin{aligned}
\eta &\leftarrow \eta\,(1 - dt/\tau) + \xi_t\, dt/\tau \\
\nu &= \left[\tfrac{r_0}{2}\, F(\beta \eta) + \rho\right]_+, \qquad
      F(x) = \begin{cases} x & x > 0 \\ 1 & x \le 0 \end{cases} \\
\rho &\leftarrow \rho + (r_0 - \nu)\, dt / 400\,\text{ms}
\end{aligned}
```

| Field | Default | Units | Meaning |
|:------|:--------|:------|:--------|
| `β` | `0` | - | gain of the noise |
| `τ` | `50ms` | ms | noise filter time constant |
| `r0` | `1kHz` | 1/ms | target total rate of the population |

```julia
using SpikingNeuralNetworks
SNN.@load_units
P = SNN.VariablePoisson(N = 100, param = SNN.VariablePoissonParameter(r0 = 2kHz))
SNN.monitor!(P, [:fire])
SNN.sim!([P]; duration = 500ms)
```

```@autodocs
Modules = [SNNModels]
Pages   = ["populations/poisson.jl"]
```

## Inhomogeneous Poisson population: `InhomogeneousPoisson`

The rate process of `VariablePoisson`, independent for every neuron:

```math
\begin{aligned}
\eta_i &\leftarrow \eta_i\,(1 - dt/\tau) + \xi_{i,t}\, dt/\tau \\
\nu_i &= \left[\tfrac{r_0}{2}\, F(\beta \eta_i) + \rho_i\right]_+ \\
\rho_i &\leftarrow \rho_i + (r_0 - \nu_i)\, dt / \tau_{rate} \\
P(\text{spike}) &= 1 - e^{-\nu_i dt}
\end{aligned}
```

| Field | Default | Units | Meaning |
|:------|:--------|:------|:--------|
| `β` | `0` | - | gain of the noise |
| `τ` | `50ms` | ms | noise filter time constant |
| `r0` | `1kHz` | 1/ms | target rate of each neuron |
| `rate_timescale` | `400ms` | ms | time constant of the rate feedback |

```julia
using SpikingNeuralNetworks
SNN.@load_units
P = SNN.Population(SNN.InhomogeneousPoissonParam(r0 = 10Hz, β = 5); N = 100)
SNN.monitor!(P, [:fire])
SNN.sim!([P]; duration = 500ms)
```

```@autodocs
Modules = [SNNModels]
Pages   = ["populations/inhomogeneous_poisson.jl"]
```

## Relay population: `Identity`

Neuron ``i`` fires in the step after it receives positive input `g` (any target symbol maps to `g`).

```julia
using SpikingNeuralNetworks
SNN.@load_units
P = SNN.PoissonPopulation(N = 10, param = SNN.PoissonParameter(50Hz))
Id = SNN.Identity(N = 10)
s = SNN.SpikingSynapse(P, Id, :g; conn = (μ = 1, p = 1.0))
model = SNN.compose(; P, Id, s)
SNN.monitor!(Id, [:fire])
SNN.sim!(model, 100ms)
```

```@autodocs
Modules = [SNNModels]
Pages   = ["populations/identity.jl"]
```
