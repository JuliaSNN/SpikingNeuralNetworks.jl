# Rate models

```@meta
CurrentModule = SNNModels
```

`Rate` and `WilsonCowan` (rate units, same dynamics), `SigmoidRate` (rate units with a time constant and a sigmoid output in
firing-rate units, coupled to spiking populations) and `HetRec` (stochastic spiking with heterogeneous dendritic time constants).

| Model | Reference | Integration |
|:------|:----------|:------------|
| `Rate` | none | forward Euler |
| `WilsonCowan` | named after Wilson and Cowan (1972), Biophys. J. 12:1-24, [10.1016/S0006-3495(72)86068-5](https://doi.org/10.1016/S0006-3495(72)86068-5); see the note | forward Euler |
| `SigmoidRate` | Wilson and Cowan (1972); Amari (1977); Pinto and Ermentrout (2001), see the note | forward Euler |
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

## `WilsonCowan`

Same dynamics and integration as `Rate`.

**Reference:** Wilson and Cowan (1972), Biophys. J. 12:1-24, [10.1016/S0006-3495(72)86068-5](https://doi.org/10.1016/S0006-3495(72)86068-5).

!!! note "Implementation note"
    The population only carries the name: it does not implement the coupled excitatory/inhibitory equations of the reference.
    For the excitatory-inhibitory Wilson-Cowan model use two [`SigmoidRate`](@ref) populations (see below).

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

## Sigmoid rate units: `SigmoidRate`

Rate units with a time constant and a sigmoid transfer function. The output `r` is a firing rate in library units (kHz,
`20Hz == 0.02f0`), so the population couples to spiking populations (`SpikeRateSynapse` in, `RateSpikeSynapse` out) and to other
rate units (`RateSynapse`).

```math
\tau \frac{dx}{dt} = -x + g + I, \qquad r = \frac{r_{max}}{1 + e^{-\beta (x - \theta)}}
```

``g`` is the input of the step (written by the connections, reset after each step), ``I`` an external input. The input ``x``
carries the units of whatever drives it; ``\beta`` is in 1/[x] and ``\theta`` in [x].

| Field of `SigmoidRateParameter` | Default | Units | Meaning |
|:--------------------------------|:--------|:------|:--------|
| `τ` | `10ms` | ms | time constant of `x` |
| `rmax` | `100Hz` | kHz | maximal rate |
| `β` | `1.0` | 1/[x] | slope of the sigmoid |
| `θ` | `4.0` | [x] | half-activation input, `F(θ) = rmax/2` |

`τ`, `rmax` and `β` must be positive and all four finite (`ArgumentError`). The initial state is `x = 0`. Record `:x`, `:r` or `:g`
(a recorded `:g` is zero, because populations are recorded after their update). Float32 and Float64 populations
(`SigmoidRate(VFT = Vector{Float64})`).

**Integration:** forward Euler, `x += dt/τ (-x + g + I)`, then `r = F(x)`, then `g = 0`. The logistic is computed as
`(rmax/2)(1 + tanh(β (x - θ)/2))` so that the Float32 loop vectorises. The scheme is stable for `dt < 2τ` and accurate for
`dt ≪ τ` (not checked).

**Inputs and weights.** One weight means the same input on every path into a unit. `RateSynapse` from rates ``r_j`` gives
``\sum_j W_{ij} r_j``. `SpikeRateSynapse` from spikes gives ``\sum_j W_{ij} S_j(t)``, whose time average is
``\sum_j W_{ij} \nu_j``; one spike of weight ``W`` makes `x` jump by `W/τ`. A rate model with weights ``W`` is therefore the mean
field of the same weights on spikes. Weights onto a `SigmoidRate` unit have units of [x]·ms. `RateSpikeSynapse` goes the other way:
from the rates to a synaptic target of a spiking population ([Connections](connections.md)).

**Fixed points.** The fixed points ``x^* = W r^* + I`` of a network of `SigmoidRate` units are those of the activity form
``r^* = F(W r^* + I)``. An excitatory-inhibitory Wilson-Cowan model is two `SigmoidRate` populations coupled by four `RateSynapse`
(example below). Coupling to a spiking population: [Coupled rate and spiking areas](multiscale.md).

!!! note "Relation to the Wilson-Cowan equations"
    The model is the voltage form (Amari; Pinto and Ermentrout) of the Wilson-Cowan equations, without the refractory factor
    ``(1 - r_{ref} r)``. The voltage form is used because spikes enter `g` as pulses `W/dt`, which must enter linearly; in
    the activity form the sigmoid would act on the pulse and the result would depend on `dt`.

**References:** Wilson and Cowan (1972), Biophys. J. 12:1-24; Amari (1977), Biol. Cybern.; Pinto and Ermentrout (2001), SIAM J. Appl. Math.

```julia
using SpikingNeuralNetworks
SNN.@load_units
# excitatory-inhibitory Wilson-Cowan pair: weights in mV·ms (inputs in mV, rates in kHz)
param = SNN.SigmoidRateParameter(τ = 20ms, rmax = 100Hz, β = 0.5, θ = 10.0)
E = SNN.SigmoidRate(N = 1, param = param, name = "E")
I = SNN.SigmoidRate(N = 1, param = param, name = "I")
EE = SNN.RateSynapse(E, E; conn = fill(150.0, 1, 1))
EI = SNN.RateSynapse(E, I; conn = fill(200.0, 1, 1))
IE = SNN.RateSynapse(I, E; conn = fill(-250.0, 1, 1))
II = SNN.RateSynapse(I, I; conn = fill(-100.0, 1, 1))
E.I .= 10.0
SNN.monitor!([E, I], [:r])
SNN.sim!([E, I], [EE, EI, IE, II]; duration = 500ms)
```

A rate population driving a spiking one, and the spikes driving it back:

```julia
using SpikingNeuralNetworks
SNN.@load_units
R = SNN.SigmoidRate(N = 1)
R.I .= 6.0
E = SNN.IF(N = 100)
RE = SNN.RateSpikeSynapse(R, E, :ge; conn = fill(1.0, 100, 1))
ER = SNN.SpikeRateSynapse(E, R; conn = fill(0.01, 1, 100))
SNN.sim!([R, E], [RE, ER]; duration = 100ms)
```

```@autodocs
Modules = [SNNModels]
Pages   = ["populations/sigmoid_rate.jl"]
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
P = SNN.PoissonPopulation(N = 50, param = SNN.PoissonParameter(20Hz))
s = SNN.SpikingSynapse(P, H, :glu; conn = (μ = 1, p = 0.2))
model = SNN.compose(; P, H, s)
SNN.monitor!(H, [:fire, :v_s])
SNN.sim!(model, 200ms)
```

```@autodocs
Modules = [SNNModels]
Pages   = ["populations/hetrec.jl"]
```
