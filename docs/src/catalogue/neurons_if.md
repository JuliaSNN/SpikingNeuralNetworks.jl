# Integrate-and-fire neurons

```@meta
CurrentModule = SNNModels
```

`IF`, `AdEx`, `ExtendedIF` and `GLIF`. `IF` and `AdEx` combine a neuron model (`param`), a
[synapse model](synapses.md) (`synapse`, which gives ``I_{syn}``) and spike parameters (`spike`); `GLIF` combines a neuron model
and a synapse model (its refractory period is a model parameter).

| Model | Reference | Integration |
|:------|:----------|:------------|
| `IF` | Gerstner et al. (2014), *Neuronal Dynamics*, Cambridge University Press, [10.1017/CBO9781107447615](https://doi.org/10.1017/CBO9781107447615); adaptation as in Brette and Gerstner (2005) | forward Euler |
| `AdEx` | Brette and Gerstner (2005), J. Neurophysiol. 94:3637-3642, [10.1152/jn.00686.2005](https://doi.org/10.1152/jn.00686.2005) | forward Euler |
| `ExtendedIF` | none | forward Euler |
| `GLIF` | Teeter et al. (2018), Nat. Commun. 9:709, [10.1038/s41467-017-02717-4](https://doi.org/10.1038/s41467-017-02717-4) | exact for an input held at its step mean |

All advance by one step of length `dt` (default `0.125ms`); the absolute refractory period is
`round(τabs / dt)` steps (`round(t_ref / dt)` for `GLIF`).

```@autodocs
Modules = [SNNModels]
Pages   = ["populations/populations.jl", "generalized_if/gif.jl"]
```

## `IF`

```math
\begin{aligned}
\tau_m \frac{dv}{dt} &= -(v - E_l) + R\,(I - w) - R\, I_{syn} \\
\tau_w \frac{dw}{dt} &= a\,(v - E_l) - w
\end{aligned}
```

Spike when ``v > V_t``: ``v \leftarrow V_r``, ``w \leftarrow w + b``, refractory for `spike.τabs`.
`τw = 0` (default) disables adaptation. A leaky integrate-and-fire neuron with an adaptation current ``w``.

| Field | Default | Units | Meaning |
|:------|:--------|:------|:--------|
| `C`, `gl` | unset | pF, nS | give `τm = C / gl`, `R = 1nS / gl` |
| `τm` | `15ms` | ms | membrane time constant |
| `R` | `0.06` | GΩ | membrane resistance |
| `Vt` | `-50mV` | mV | spike threshold |
| `Vr` | `-60mV` | mV | reset potential |
| `El` | `-70mV` | mV | leak reversal potential |
| `a` | `0` | nS | subthreshold adaptation |
| `b` | `0` | pA | spike-triggered adaptation increment |
| `τw` | `0` | ms | adaptation time constant |

**Integration:** forward Euler. Per step: `v` (with the old `w`), spike test, then `w` (with the updated `v`) if `τw > 0`.

```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 100, param = SNN.IFParameter(C = 281pF, gl = 40nS, a = 4nS, b = 80.5pA, τw = 144ms))
E.I .= 1nA
SNN.monitor!(E, [:v, :w, :fire])
SNN.sim!([E]; duration = 200ms)
```

```@autodocs
Modules = [SNNModels]
Pages   = ["generalized_if/if.jl"]
```

## `AdEx`

```math
\begin{aligned}
\tau_m \frac{dv}{dt} &= -(v - E_l) + \Delta_T \exp\!\left(\frac{v - \theta}{\Delta_T}\right)
                        - R\, I_{syn} - R\, w + R\, I \\
\tau_w \frac{dw}{dt} &= a\,(v - E_l) - w \\
\tau_A \frac{d\theta}{dt} &= V_t - \theta
\end{aligned}
```

The exponential term captures spike initiation and the adaptation variable ``w`` the effective dynamics of
spike-frequency adaptation. Spike when ``v \geq 0`` mV: ``v \leftarrow V_r`` at the next step, ``w \leftarrow w + b``,
``\theta \leftarrow \theta + A_t``, refractory for `spike.τabs`.

| Field | Default | Units | Meaning |
|:------|:--------|:------|:--------|
| `C` | `281pF` | pF | membrane capacitance |
| `gl` | `40nS` | nS | leak conductance |
| `τm`, `R` | `C / gl`, `1nS / gl` | ms, GΩ | membrane time constant and resistance |
| `Vt` | `-50mV` | mV | threshold of the exponential term |
| `Vr` | `-70.6mV` | mV | reset potential |
| `El` | `-70.6mV` | mV | leak reversal potential |
| `ΔT` | `2mV` | mV | slope factor |
| `τw` | `144ms` | ms | adaptation time constant |
| `a` | `4nS` | nS | subthreshold adaptation |
| `b` | `80.5pA` | pA | spike-triggered adaptation increment |

**Integration:** forward Euler. Per step: reset if the neuron fired in the previous step, `w` (old `v`), `v`, `θ`, spike test.

```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.AdEx(N = 10, param = SNN.AdExParameter(), spike = SNN.PostSpike(τabs = 2ms, At = 2mV, τA = 30ms))
E.I .= 1nA
SNN.monitor!(E, [:v, :w, :fire])
SNN.sim!([E]; duration = 500ms)
```

!!! note "Implementation note"
    The spike is detected at ``v \geq 0`` mV with a peak of 20 mV, whatever `Vt`; `spike.AP_membrane` is not used. During the
    refractory period `w` and `θ` are frozen, whereas `IF` keeps integrating `w`.

```@autodocs
Modules = [SNNModels]
Pages   = ["generalized_if/adex.jl"]
```

## Membrane parameters

`C`, `gl`, `R` and `τm` are tied by ``\tau_m = C / g_L`` and ``R = 1\,\mathrm{nS} / g_L``:

| given | result |
|---|---|
| nothing | default pair |
| one value | `ArgumentError` |
| two values | the other two are derived |
| more than two | accepted if consistent within 0.1 % |

```julia
using SpikingNeuralNetworks
SNN.@load_units
p = SNN.AdExParameter(gl = 40nS, τm = 20ms)     # C = 800pF
SNN.@update! p τm = 10ms                         # gl kept: C = 400pF
q = SNN.with_membrane(p; C = 281pF, gl = 40nS)   # new pair: τm = 7.025ms
```

```@autodocs
Modules = [SNNModels]
Pages   = ["generalized_if/membrane.jl"]
```

## `PostSpike`

| Field | Default | Units | Meaning |
|:------|:--------|:------|:--------|
| `At` | `0mV` | mV | adaptive-threshold increment per spike |
| `τA` | `30ms` | ms | relaxation time of the threshold |
| `AP_membrane` | `20mV` | mV | somatic potential during the action potential (dendritic models) |
| `τabs` | `2ms` | ms | absolute refractory period |
| `up` | `1ms` | ms | action-potential duration (dendritic models) |

```@autodocs
Modules = [SNNModels]
Pages   = ["spike/postspike.jl"]
```

## Heterogeneous parameters

```julia
using SpikingNeuralNetworks
SNN.@load_units
param = SNN.make_heterogeneous(SNN.AdExParameter(), 50; El = SNN.SNNModels.Uniform(-72mV, -68mV))
E = SNN.AdEx(N = 50, param = param)
SNN.sim!([E]; duration = 100ms)
```

## `ExtendedIF`

Conductance-based integrate-and-fire neuron with excitatory, PV-like and SST-like conductances and an excitation-SST interaction; no `synapse` field.

```math
\begin{aligned}
C_m \frac{dv}{dt} &= g_l (E_l - v) + g_E (E_e - v) + g_{PV} (E_i - v) + g_{SST} (E_i - v)
                    - \alpha\, g_E\, g_{SST} (E_e - v) + I \\
\frac{dg_E}{dt} &= -\frac{g_E}{\tau_e}, \qquad
\frac{dg_{PV}}{dt} = -\frac{g_{PV}}{\tau_i}, \qquad
\frac{dg_{SST}}{dt} = -\frac{g_{SST}}{\tau_i}
\end{aligned}
```

| Field | Default | Units | Meaning |
|:------|:--------|:------|:--------|
| `Cm` | `250pF` | pF | membrane capacitance |
| `Vt` | `-40mV` | mV | spike threshold |
| `Vr` | `-65mV` | mV | reset potential |
| `El` | `-70mV` | mV | leak reversal potential |
| `gl` | `10nS` | nS | leak conductance |
| `τe` | `6ms` | ms | decay of `g_Exc` |
| `τi` | `20ms` | ms | decay of `g_PV` and `g_SST` |
| `E_i` | `-75mV` | mV | inhibitory reversal potential |
| `E_e` | `0mV` | mV | excitatory reversal potential |
| `τabs` | `5ms` | ms | absolute refractory period |
| `α` | `0` | 1/nS | excitation-SST interaction strength |

Targets: `:g_Exc` (`:ge`, `:glu`), `:g_PV` (`:gi`, `:gaba`), `:g_SST`.

**Integration:** forward Euler. Per step the three conductances decay, then `v` is advanced; refractory for `round(τabs / dt)` steps.

```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.ExtendedIF(N = 10, param = SNN.ExtendedIFParameter(α = 0.01))
E.I .= 400pA
SNN.monitor!(E, [:v, :fire])
SNN.sim!([E]; duration = 100ms)
```

```@autodocs
Modules = [SNNModels]
Pages   = ["generalized_if/if_extended.jl"]
```

## `GLIF`

The generalized leaky integrate-and-fire models of Teeter et al. (2018), the point models of the Allen Cell Types Database, in five
levels selected by three mechanism flags (as in NEST `glif_psc`): a spike-dependent threshold (R), after-spike currents (ASC) and a
voltage-dependent (adapting) threshold (A).

| Level | Model | R | ASC | A |
|:------|:------|:--|:----|:--|
| 1 | LIF | | | |
| 2 | LIF-R | yes | | |
| 3 | LIF-ASC | | yes | |
| 4 | LIF-R-ASC | yes | yes | |
| 5 | LIF-R-ASC-A | yes | yes | yes |

```math
\begin{aligned}
C \frac{dV}{dt} &= -g_l (V - E_l) + I + \sum_j I_j - I_{syn} \\
\frac{d\theta_s}{dt} &= -b_s\,\theta_s, \qquad \frac{dI_j}{dt} = -k_j I_j, \qquad
\frac{d\theta_v}{dt} = a_v (V - E_l) - b_v\,\theta_v
\end{aligned}
```

Spike when ``V > V_t + \theta_s + \theta_v``. The neuron is then refractory for `t_ref` (state frozen) and reset with
``V \leftarrow E_l + f_v (V - E_l) + \delta_v`` (``V_r`` without R), ``\theta_s \leftarrow \theta_s e^{-b_s t_{ref}} + a_s``,
``I_j \leftarrow r_j I_j e^{-k_j t_{ref}} + \delta I_j``; ``\theta_v`` is unchanged.

| Field | Default (NEST `glif_psc`) | Units | NEST name | Meaning |
|:------|:--------|:------|:----------|:--------|
| `C` | `58.72` | pF | `C_m` | capacitance |
| `gl` | `9.43` | nS | `g` | membrane conductance |
| `El` | `-78.85` | mV | `E_L` | resting potential |
| `Vt` | `-51.68` | mV | `V_th` | instantaneous threshold (absolute) |
| `Vr` | `-78.85` | mV | `V_reset` | reset potential without R |
| `t_ref` | `3.75` | ms | `t_ref` | refractory period |
| `a_s`, `b_s` | `0.37`, `0.009` | mV, 1/ms | `th_spike_add`, `th_spike_decay` | spike component of the threshold (R) |
| `f_v`, `δv` | `0.20`, `18.51` | -, mV | `voltage_reset_fraction`, `voltage_reset_add` | voltage reset (R) |
| `a_v`, `b_v` | `0.005`, `0.09` | 1/ms | `th_voltage_index`, `th_voltage_decay` | voltage component of the threshold (A) |
| `asc_init`, `asc_k`, `asc_amp`, `asc_r` | `[0, 0]`, `[0.003, 0.1]`, `[-9.18, -198.94]`, `[1, 1]` | pA, 1/ms, pA, - | `asc_init`, `asc_decay`, `asc_amps`, `asc_r` | after-spike currents (ASC) |
| `spike_dependent_threshold`, `after_spike_currents`, `adapting_threshold` | `false` | | same | level flags |

`GLIFParameter(level; kwargs...)` sets the flags of a level. Allen Cell Types Database configurations (`neuron_config` JSON) and NEST /
BMTK `glif_psc` dictionaries convert with `glif_parameter_from_allen` and `glif_parameter_from_nest` (the caller parses the file, e.g.
with `JSON.parsefile`); `glif_synapse_from_nest` gives the `AlphaCurrentSynapse` of the dictionary's `tau_syn`. The default synapse is
`AlphaCurrentSynapse` (targets `:r1`, `:r2`, ...); any synapse model of the library works. `glif_level(param)` returns the level of a
parameter set.

**Validation of the parameters** (as NEST): flag combinations other than the five levels, non-positive `C`, `gl`, `t_ref`, `asc_k`
(with ASC), `b_s` (with R) or `b_v` (with A), `asc_r` or `f_v` outside `[0, 1]`, and `Vr >= Vt` without R are an `ArgumentError`. With R, a
warning is issued when the reset voltage is not below the threshold after a spike. Parameters are per population: per-neuron
(heterogeneous) values are not supported, use one population per cell model.

**Integration:** the model is linear between spikes and is integrated exactly for an input held at its step mean: an exponential step
of the membrane, the exact means of the after-spike currents and of the synaptic current over the step (exact for
`AlphaCurrentSynapse`), and the exact solution of both threshold components. The voltage component follows the membrane whatever
drives it, the synaptic current included. The reset starts from the voltage that crossed the threshold: with R, a large one-step
overshoot raises the reset and can place it above the threshold, so the neuron fires again right after the refractory period. Float32
and Float64; no allocation per step.

**Cost** (one thread, ``N = 10\,000``, `dt = 0.1 ms`, every neuron spiking, Float32; `bench/glif_bench.jl` of SNNModels, and
`validation/glif/README.md`, whose run was on a shared machine): 1.4 ns per neuron and step for level 1, 2.0 ns for level 5 with one
receptor, 6.2 ns for level 5 with the four BMTK receptors, against 1.0 ns for `IF` with `CurrentSynapse`.

Comparison with other implementations: the Allen SDK (the simulator of the fits) integrates the membrane with forward Euler; spike
times agree as both step sizes shrink (median difference 0.008 ms at dt 0.001 ms for the cell tested). NEST `glif_psc` resets from the
voltage of the previous step, leaves the synaptic current out of the voltage threshold and delays inputs by one step; at dt 0.1 ms single
neurons give the same spike counts (median offset 0.1-0.2 ms) and the BMTK network `point_450glifs` (7 cell types, 3 s, dt 0.1 ms, Float64) gives rates within
0.13 Hz of NEST per cell type (mean ISI CV within 0.02).

```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.GLIF(N = 10, param = SNN.GLIFParameter(5), synapse = SNN.AlphaCurrentSynapse(τ = [5.5ms, 8.5ms]))
E.I .= 300pA
SNN.monitor!(E, [:v, :θ, :fire])
SNN.sim!([E]; duration = 500ms)
```

```@autodocs
Modules = [SNNModels]
Pages   = ["generalized_if/glif/glif_parameter.jl", "generalized_if/glif/allen_conversion.jl", "generalized_if/glif/glif.jl"]
```
