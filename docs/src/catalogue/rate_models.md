# Rate models

```@meta
CurrentModule = SNNModels
```

`Rate` and `WilsonCowan` (rate units with a `tanh` output, same dynamics), `SigmoidRate` (rate units with a time constant and a
sigmoid output in firing-rate units, the building block of Wilson-Cowan models and of rate areas coupled to spiking areas) and
`HetRec` (stochastic spiking with heterogeneous dendritic time constants).

| Model | Reference | Integration |
|:------|:----------|:------------|
| `Rate` | none | forward Euler |
| `SigmoidRate` | Wilson and Cowan (1972); Amari (1977); Pinto and Ermentrout (2001) (voltage form) | forward Euler |
| `WilsonCowan` | named after Wilson and Cowan (1972), Biophys. J. 12:1-24, [10.1016/S0006-3495(72)86068-5](https://doi.org/10.1016/S0006-3495(72)86068-5); see the note | forward Euler |
| `HetRec` | none | forward Euler, stochastic spike per step |

## Rate units: `Rate`

```math
\frac{dx}{dt} = -x + g + I, \qquad r = \tanh(x)
```

Time constant 1 ms, no parameters. ``g`` is the input of the step (written by `RateSynapse`,
reset after each step), ``I`` an external input. Record `:x` or `:r`.

**Integration:** forward Euler, `x += dt (-x + g + I)`, then `r = tanh(x)`, then `g = 0`.

```julia
using SpikingNeuralNetworks
SNN.@load_units
R = SNN.Rate(N = 100)
syn = SNN.RateSynapse(R, R; μ = 1.0, p = 0.2)
model = SNN.compose(; R, syn)
SNN.monitor!(R, [:r])
SNN.sim!(model, 50ms)
```

```@autodocs
Modules = [SNNModels]
Pages   = ["populations/rate.jl"]
```

## Sigmoid rate units: `SigmoidRate`

```math
\tau \frac{dx}{dt} = -x + g + I, \qquad r = F(x) = \frac{r_{max}}{1 + e^{-\beta (x - \theta)}}
```

Time in ms, ``r`` in kHz (library units: `20Hz == 0.02f0`). The input ``x`` carries the units of whatever drives it (e.g. mV of
mean membrane input); ``\beta`` is in 1/[x], ``\theta`` in [x]. ``g`` is the input of the step written by the connections,
``I`` an external input. Record `:x`, `:r` (a recorded `:g` is zero).

**Integration:** forward Euler, `x += dt/τ (-x + g + I)`, then `r = F(x)`, then `g = 0`. Stable for `dt < 2τ`, accurate for
`dt ≪ τ` (not checked). Float32 and Float64; the initial state is `x = 0`. The logistic is evaluated as
``(r_{max}/2)(1 + \tanh(\beta (x - \theta)/2))``, which is equal to it, so that the Float32 loop vectorises: ``r = r_{max}/2`` exactly at
``x = \theta`` and ``r = 0`` exactly far below it. `τ`, `rmax` and `β` must be positive and all four parameters finite (`ArgumentError`).

**Weights (mean-field reading).** One weight means the same input on every path into a unit: from rates (`RateSynapse`) the
input is ``\sum_j W_{ij} r_j``; from spike trains (`SpikeRateSynapse`) it is ``\sum_j W_{ij} S_j(t)``, whose time average is
``\sum_j W_{ij} \nu_j``, and a spike makes ``x`` jump by ``W/\tau``. A rate model with weights ``W`` is the mean field of the same
weights on spikes. Weights onto a `SigmoidRate` unit have units of [x]·ms.

**Fixed points and Wilson-Cowan.** The fixed points ``x^* = W r^* + I`` are those of the activity form ``r^* = F(W r^* + I)``.
The model is the voltage (Amari, Pinto-Ermentrout) form of the Wilson-Cowan equations without the refractory factor; an
excitatory-inhibitory Wilson-Cowan model is two `SigmoidRate` populations coupled by four `RateSynapse`. Coupling a `SigmoidRate`
population to a spiking population: [Coupled rate and spiking areas](multiscale.md).

| Field | Default | Units | Meaning |
|:------|:--------|:------|:--------|
| `τ` | `10ms` | ms | time constant of `x` |
| `rmax` | `100Hz` | kHz | maximal rate |
| `β` | `1.0` | 1/[x] | slope |
| `θ` | `4.0` | [x] | half-activation input |

**References:** Wilson and Cowan (1972), Biophys. J.; Amari (1977), Biol. Cybern.; Pinto and Ermentrout (2001), SIAM J. Appl. Math.

```julia
using SpikingNeuralNetworks
SNN.@load_units
# excitatory-inhibitory Wilson-Cowan pair: inputs in mV, rates in kHz, weights in mV·ms
param = SNN.SigmoidRateParameter(τ = 20ms, rmax = 100Hz, β = 0.5, θ = 10.0)
E = SNN.SigmoidRate(N = 1, param = param, name = "E")
I = SNN.SigmoidRate(N = 1, param = param, name = "I")
EE = SNN.RateSynapse(E, E; conn = fill(150.0, 1, 1))
EI = SNN.RateSynapse(E, I; conn = fill(200.0, 1, 1))
IE = SNN.RateSynapse(I, E; conn = fill(-250.0, 1, 1))
II = SNN.RateSynapse(I, I; conn = fill(-100.0, 1, 1))
E.I .= 10.0   # steady state: r_E ≈ 59 Hz, r_I ≈ 32 Hz
model = SNN.compose(; E, I, EE, EI, IE, II, silent = true)
SNN.monitor!(model.pop, [:r])
SNN.sim!(model, 500ms)
```

```@autodocs
Modules = [SNNModels]
Pages   = ["populations/sigmoid_rate.jl"]
```

## `WilsonCowan`

Same dynamics and integration as `Rate`. For the excitatory-inhibitory Wilson-Cowan model with time constants and a sigmoid,
use two `SigmoidRate` populations coupled by `RateSynapse` (see the `SigmoidRate` section above).

**Reference:** Wilson and Cowan (1972), Biophys. J. 12:1-24, [10.1016/S0006-3495(72)86068-5](https://doi.org/10.1016/S0006-3495(72)86068-5).

!!! note "Implementation note"
    The population only carries the name: it does not implement the coupled excitatory/inhibitory equations of the reference.

```julia
using SpikingNeuralNetworks
SNN.@load_units
W = SNN.WilsonCowan(N = 10)
W.I .= 0.2
SNN.monitor!(W, [:r])
SNN.sim!([W]; duration = 20ms)
```

```@autodocs
Modules = [SNNModels]
Pages   = ["populations/wilsoncowan.jl"]
```

## Heterogeneous dendritic timescales: `HetRec`

Each neuron owns `Nd` dendrites with time constants sampled from `τd`; its soma also reads each
dendrite of the other neurons with probability `overlap`. Inputs target the dendrites (`:glu`,
`:gaba`, size `N * Nd`).

```math
\begin{aligned}
\tau_d\, \frac{dv_d}{dt} &= -v_d + g_E - g_I \\
\tau_m\, \frac{dv_s^i}{dt} &= \sum_{d \in \mathcal{D}_i} \left(v_d - v_s^i\right) \\
P(\text{spike of } i \text{ in } dt) &= r_i\, \sigma\!\left(k\, (v_s^i - a_i)\right) dt,
\qquad \sigma(x) = \frac{1}{1 + e^{-x}}
\end{aligned}
```

``r_i`` (from `rate`) is the maximal rate, ``k`` = `steepness`, ``a_i`` an adaptive baseline
(time constant `τrate`, +1 per spike).

**Integration:** forward Euler. Per step: dendrites `v_d += dt (-v_d - is) / τd`, soma `v_s += dt/τm Σ_d (v_d - v_s)` (with ``k`` connected
dendrites the soma relaxes to their mean with time constant ``τ_m/k``), baseline decay, then one Bernoulli trial of probability
``r_i σ(k (v_s - a_i)) dt``; refractory for `round(τabs / dt)` steps. Reference: none.

| Field | Default | Units | Meaning |
|:------|:--------|:------|:--------|
| `Nd` | `2` | - | dendrites per neuron |
| `overlap` | `0.5` | - | probability of reading another neuron's dendrite |
| `τd` | `Uniform(10, 100)` | ms | distribution of dendritic time constants |
| `rate` | `Uniform(0, 1)` | 1/ms | distribution of maximal rates |
| `τabs` | `5ms` | ms | absolute refractory period |
| `steepness` | `1` | 1/mV | slope of the sigmoid |
| `τm` | `20ms` | ms | somatic time constant |
| `τrate` | `100ms` | ms | time constant of the adaptive baseline |

```julia
using SpikingNeuralNetworks
SNN.@load_units
H = SNN.Population(SNN.HetRecParameter(Nd = 3, overlap = 0.2); N = 20)
P = SNN.Poisson(N = 50, param = SNN.PoissonParameter(20Hz))
s = SNN.SpikingSynapse(P, H, :glu; conn = (μ = 1, p = 0.2))
model = SNN.compose(; P, H, s)
SNN.monitor!(H, [:fire, :v_s])
SNN.sim!(model, 200ms)
```

```@autodocs
Modules = [SNNModels]
Pages   = ["populations/hetrec.jl"]
```
