# Coupled rate and spiking areas

```@meta
CurrentModule = SNNModels
```

A rate population (`SigmoidRate`) and a spiking population can drive each other: the rate area sends the expected input of Poisson
trains to the spiking area (`RateSpikeSynapse`), and the spikes of the spiking area enter the rate area as delta inputs
(`SpikeRateSynapse`). The four parts are documented where their family lives; this page gives the overview, the units, a runnable
example and what the validation measured.

!!! note "Availability"
    `SigmoidRate`, `RateSpikeSynapse`, the keyword `conn` of `RateSynapse` and `SpikeRateSynapse`, and the export of `SpikeRateSynapse`
    are in SNNModels 2.5.0.

## Building blocks

| Direction | Connection | Equation and details | Weight `conn` |
|:----------|:-----------|:---------------------|:--------------|
| rate -> rate | `RateSynapse` | [Connections](connections.md#RateSynapse): ``g_i \leftarrow g_i + \sum_j W_{ij} r_j`` | [x]·ms |
| spikes -> rate | `SpikeRateSynapse` | [Connections](connections.md#SpikeRateSynapse): ``g_i \leftarrow g_i + W_{ij}/dt`` per spike | [x]·ms |
| rate -> spikes | `RateSpikeSynapse` | [Connections](connections.md#RateSpikeSynapse): ``g_i \leftarrow g_i + dt \sum_j W_{ij} r_j`` | per-spike increment of the target (e.g. nS) |
| rate unit | `SigmoidRate` | [Rate models](rate_models.md#Sigmoid-rate-units:-SigmoidRate): ``\tau\,dx/dt = -x + g + I``, ``r = F(x)`` | |

Population side: a `SigmoidRate` accepts any target symbol (mapped to `g`); its output `r` is the field read by `RateSynapse` and
`RateSpikeSynapse`. `RateSpikeSynapse` takes the target of a `SpikingSynapse` (`sym`, `comp`): `:ge`, `:gi` of `IF`, the receptor of a
dendrite of `Tripod`, `Multipod`, `BallAndStick`, or an `Identity`.

## Units

| Quantity | Unit |
|:---------|:-----|
| time, `τ`, `dt` | ms |
| rate `r`, `rmax` | kHz (library units: `20Hz == 0.02f0`) |
| input `x`, `I`, `θ` of a `SigmoidRate` | [x], the unit of whatever drives it (mV for a mean membrane input); `β` in 1/[x] |
| weight onto a `SigmoidRate` (`RateSynapse`, `SpikeRateSynapse`) | [x]·ms; a spike of weight ``W`` makes `x` jump by ``W/\tau`` |
| weight of a `RateSpikeSynapse` | the per-spike increment of the target variable (nS for a conductance), as the weight of a `SpikingSynapse` |

One weight onto a rate unit means the same input from a rate ``r_j`` and from a spike train of mean rate ``\nu_j = r_j``. Onto a
spiking target, a `RateSpikeSynapse` delivers the expected value of the Poisson input of rates ``r_j`` and weights ``W_{ij}``, without
its fluctuations (add a `PoissonStimulus` for those). The input written in a step is used by the target in the next step.

## The `conn` keyword

`RateSynapse`, `SpikeRateSynapse` and `RateSpikeSynapse` take an explicit matrix `conn` of size `N_post x N_pre` (`DimensionMismatch`
otherwise). `RateSynapse` and `SpikeRateSynapse` otherwise draw random weights from `μ` and `p`; with `conn` and a nonzero `μ` or `p` they
raise an `ArgumentError`. `RateSpikeSynapse` also accepts the connectivity `NamedTuple` of `SpikingSynapse`, e.g. `(p = 1.0, μ = 24nS)`.

## Precision

A rate connection has the floating-point type of its target variable (`Float32` or `Float64`): weights, parameter and the aliased
vectors. The populations on both sides must have the same type, otherwise the constructor raises an `ArgumentError` that names both
types, for example for a Float32 target and a Float64 `SigmoidRate`:

```
ArgumentError: RateSpikeSynapse mixes precisions: the target `g` is Float32 but the presynaptic rate `pre.r` is Float64. ...
```

Build a Float64 network with `VFT = Vector{Float64}` on every population, rate and spiking (see [Populations](../populations.md)).

## Example

A rate unit `RE` and 200 `IF` neurons `E` coupled in both directions; `E` also receives a Poisson drive. Weights: `RE` -> `E` a
per-spike increment of 3 nS, `E` -> `RE` 0.5 mV·ms per spike, external input of `RE` 10 mV.

```julia
using SpikingNeuralNetworks, Random, Statistics
SNN.@load_units
Random.seed!(1)
RE = SNN.SigmoidRate(N = 1, param = SNN.SigmoidRateParameter(τ = 20ms, rmax = 100Hz, β = 0.2, θ = 15.0), name = "RE")
E = SNN.IF(N = 200, name = "E")
drive = SNN.PoissonStimulus(E, :ge; param = SNN.PoissonFixed(rate = 2kHz, μ = 0.5))   # 0.5 nS per input spike
RE_E = SNN.RateSpikeSynapse(RE, E, :ge; conn = fill(3.0, 200, 1))                    # rate area -> spiking area
E_RE = SNN.SpikeRateSynapse(E, RE; conn = fill(0.5, 1, 200))                         # spiking area -> rate area
RE.I .= 10.0
SNN.monitor!(RE, [:r])
SNN.monitor!(E, [:fire]; monitor_rate = 50Hz)
model = SNN.compose(; RE, E, RE_E, E_RE, drive, silent = true)
SNN.sim!(model; duration = 1000ms)
r = SNN.record(RE, :r, interpolate = false)[1, :]
fr, _ = SNN.firing_rate(E; interval = 500ms:1000ms)
println("RE rate (Hz): ", mean(r[501:end]) / Hz, "  E rate (Hz): ", mean(fr))
```

One thread, Float32, `dt = 0.125 ms`: the last 500 ms give `RE` 37.3 Hz and `E` 21.6 Hz (the run is deterministic with the seed).

## What the validation measured

`validation/multiscale` of the JuliaSNN publication repository: a Vogels-Abbott conductance-based `IF` network (4000 E and 1000 I
neurons, in-degree 80 and 20, `SingleExpSynapse`, `dt = 0.1 ms`, Float32) and a rate model of two `SigmoidRate` units (`τ = 20 ms`) with
the sigmoid fitted to the transfer function of isolated neurons and the weights from the linear mean depolarisation at rest, ``x = R \sum_c K_c w_c \tau_c \nu_c (E_c - E_l)``.
Two protocols; the numbers are from `README.md` of that folder and the files it names.

**Two-way coupling** (`out/coupling/summary.csv`; coupling factors `K_R = 4`, `a_inter = 72 mV·ms`, one rescale by 0.1 of the first
guess, chosen in a pilot). A 5 mV step on the input of the rate area raises the E rate of the spiking area by 3.88 ± 0.37 Hz (10.5
standard errors); with the weights of `RateSpikeSynapse` set to 0 the change is 0.36 ± 0.26 Hz (1.4 standard errors). A probe Poisson
input on the spiking area raises the rate of the rate area by 20.7 Hz (baseline standard error 0.115 Hz); with the weights of
`SpikeRateSynapse` set to 0 the change is 4.3e-5 Hz. With ten times larger coupling factors (`K_R = 40`, `a_inter = 720 mV·ms`) the loop
saturates: E rate 100.7 Hz, the rate area at `rmax` (75.5 Hz), and the step has no resolved effect (0.96 ± 1.22 Hz). The factor 0.1
was chosen in a pilot run with only the factors 1.0 and 0.1 tried; it is not derived from a rule.

**Convergence of the rate model to the spiking network** (`out/convergence/comparison_v2.csv`, 8 drive levels, 2 seeds, uncoupled
areas). The logistic fit of the transfer function has ``R^2 = 0.989`` with systematic residuals (it gives 1.3-8.1 Hz where the neurons
are silent or nearly so, and saturates at 75.5 Hz while the measured rate still rises). The rate model has one stable fixed point at
every level, reached from all 5 initial states tried. Rates of E neurons (Hz):

| level | external drive (Hz) | network | open loop, independent Poisson recurrent input | rate-model fixed point | variance-free open loop | fixed point vs network |
|:------|:--------------------|:--------|:-------|:-------|:-------|:-------|
| 1 | 420 | 1.34 | 1.28 | 2.93 | 0.0028 | +119 % |
| 2 | 1003 | 7.49 | 7.97 | 7.57 | 0.0004 | +1.1 % |
| 3 | 1586 | 11.80 | 12.22 | 13.51 | 0.0020 | +14.5 % |
| 4 | 2169 | 15.50 | 15.72 | 20.06 | 0.0112 | +29.4 % |
| 5 | 2751 | 19.27 | 19.29 | 26.91 | 0.0390 | +39.7 % |
| 6 | 3334 | 22.34 | 22.24 | 33.92 | 0.0984 | +51.8 % |
| 7 | 3917 | 25.74 | 25.72 | 40.97 | 0.2592 | +59.2 % |
| 8 | 4500 | 28.78 | 28.80 | 47.98 | 0.4708 | +66.7 % |

Measured:

- The rate-model fixed point agrees with the network within 10 % at one level of eight (level 2); the error grows from +14.5 % at level 3
  to +66.7 % at level 8.
- A neuron driven by the external Poisson input and the recurrent input as independent Poisson trains at the network rates fires within
  6.4 % of the network rate at every level (within 1.4 % from level 4): in this network the correlations of the recurrent input change the
  rate by at most 6 %.
- A neuron with the recurrent input replaced by its mean conductance (variance-free open loop, the external drive kept) fires 0.0004-0.47 Hz
  against 1.3-28.8 Hz in the network; with the external drive also replaced by its mean the neuron is silent at all 8 levels. Removing
  the fluctuations of the recurrent input lowers the open-loop rate by 98-99.99 %. The rates of levels 1-4 rest on at most 29 spikes per
  seed (one at level 2), so the relative errors there are orders of magnitude only.
- From level 2 up the mean synaptic conductance at the network rates is 1.5-5.9 times the leak conductance, while the linear mean
  depolarisation of the rate model is 5.9-45 mV against 3.3-6.3 mV for the mean-conductance neuron (`x_eff` in `comparison_v2.csv`).

These statements concern this network and this linear mapping from the drive to the depolarisation, not rate models in general. The
library connections themselves are checked by `test/syn/rate_connections.jl` and `test/network/multiscale.jl` of SNNModels.
