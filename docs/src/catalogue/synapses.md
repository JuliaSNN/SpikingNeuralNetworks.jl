# Synapse and receptor models

```@meta
CurrentModule = SNNModels
```

A synapse model turns the weights delivered by connections into a synaptic current. It is the
field `synapse` of `IF` and `AdEx` (`soma_syn`, `dend_syn` of `Tripod`, `BallAndStick`); the target
symbol of a connection picks the input (`:ge`, `:he` -> `:glu`; `:gi`, `:hi` -> `:gaba`; other names
as given). The neuron equations subtract ``I_{syn}``: conductance models give
``I_{syn} = \sum_r g_r (V - E_r)``, current models ``I_{syn} = -(g_e - g_i)``; weights are positive.

## Summary

| Model | Type | Reference | Integration | Works with |
|:------|:-----|:----------|:------------|:-----------|
| `DeltaSynapse` | current, instantaneous | none | none (one-step pulse) | `IF`, `AdEx`, `ExtendedIF` |
| `CurrentSynapse` | current, single exponential | none | forward Euler | point neurons, dendritic neurons |
| `SingleExpSynapse` | conductance, single exponential | none | forward Euler | point neurons, dendritic neurons |
| `DoubleExpSynapse` | conductance, rise and decay | none | forward Euler | all (default of `IF`, `AdEx`) |
| `DoubleExpCurrentSynapse` | current, rise and decay | none | forward Euler | all |
| `AlphaCurrentSynapse` | current, any number of alpha-function receptors, signed weights in pA | peak normalisation of NEST `iaf_psc_alpha` and `glif_psc` | exact | `IF`, `AdEx`, `GLIF` |
| `DoubleAlphaCurrentSynapse` | current, ports with a fast and a slow alpha function | NEST `glif_psc_double_alpha` | exact | `IF`, `AdEx`, `GLIF` |
| `ReceptorSynapse` | conductance, list of receptors, NMDA block | Jahr and Stevens (1990); Eyal et al. (2018); Miles et al. (1996) | exact exponential update over a step | all (default of `Tripod`, `BallAndStick`) |
| `MultiReceptorSynapse` | as `ReceptorSynapse`, one input per receptor group | as `ReceptorSynapse` | exact exponential update | point neurons, dendritic neurons |
| `Confavreux2025Synapse` | conductance, AMPA + filtered NMDA + GABA | citation not recorded (named after Confavreux et al. 2025) | forward Euler | all |

State variables: `ge`, `gi` (and `he`, `hi` for rise and decay) for the first five models, `g`, `h` (`N x n_rec`) for the receptor models,
`gAMPA`, `gNMDA`, `gGABA` for `Confavreux2025Synapse`, `x`, `I` (`N x n_receptors`) and `I_mean` for the alpha models (`AlphaCurrentSynapseVars`). References are given in the sections below.

## Delta synapse

No parameters; the weights of the previous step act as a current for one step:

```math
I_{syn}(t) = -\left(\sum_{k \in \text{exc}} w_k - \sum_{k \in \text{inh}} w_k\right).
```

```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 10, param = SNN.IFParameter(C = 281pF, gl = 40nS), synapse = SNN.DeltaSynapse())
```

```@autodocs
Modules = [SNNModels]
Pages   = ["synapse/synapses/DeltaSynapse.jl"]
```

## Current synapse

Single-exponential current-based synapse.

```math
\frac{dg_e}{dt} = -\frac{g_e}{\tau_e} + \sum_k w_k\,\delta(t - t_k), \qquad
\frac{dg_i}{dt} = -\frac{g_i}{\tau_i} + \sum_k w_k\,\delta(t - t_k), \qquad
I_{syn} = -(g_e - g_i)
```

| Field | Default | Units | Meaning |
|:------|:--------|:------|:--------|
| `τe` | `6ms` | ms | decay time constant of the excitatory current |
| `τi` | `2ms` | ms | decay time constant of the inhibitory current |

```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 10, param = SNN.IFParameter(C = 281pF, gl = 40nS),
           synapse = SNN.CurrentSynapse(τe = 5ms, τi = 10ms))
```

```@autodocs
Modules = [SNNModels]
Pages   = ["synapse/synapses/CurrentSynapse.jl"]
```

## Single-exponential conductance synapse

```math
\frac{dg_e}{dt} = -\frac{g_e}{\tau_e} + \sum_k w_k\,\delta(t - t_k), \qquad
\frac{dg_i}{dt} = -\frac{g_i}{\tau_i} + \sum_k w_k\,\delta(t - t_k)
```
```math
I_{syn} = g_{syn,e}\, g_e\,(V - E_e) + g_{syn,i}\, g_i\,(V - E_i)
```

| Field | Default | Units | Meaning |
|:------|:--------|:------|:--------|
| `τe` | `6ms` | ms | excitatory decay time constant |
| `τi` | `0.5ms` | ms | inhibitory decay time constant |
| `E_i` | `-75mV` | mV | inhibitory reversal potential |
| `E_e` | `0mV` | mV | excitatory reversal potential |
| `gsyn_e` | `1.0` | - | excitatory conductance scaling (weights in nS) |
| `gsyn_i` | `1.0` | - | inhibitory conductance scaling |

```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 10, param = SNN.IFParameter(C = 281pF, gl = 40nS),
           synapse = SNN.SingleExpSynapse(τe = 5ms, τi = 10ms))
```

```@autodocs
Modules = [SNNModels]
Pages   = ["synapse/synapses/SingleExpSynapse.jl"]
```

## Double-exponential conductance synapse

Default of `IF` and `AdEx`:

```math
\frac{dh_e}{dt} = -\frac{h_e}{\tau_{re}} + \sum_k w_k\,\delta(t - t_k), \qquad
\frac{dg_e}{dt} = -\frac{g_e}{\tau_{de}} + h_e
```

(same for ``h_i, g_i``), ``I_{syn} = g_{syn,e} g_e (V - E_e) + g_{syn,i} g_i (V - E_i)``.

| Field | Default | Units | Meaning |
|:------|:--------|:------|:--------|
| `τre` | `1ms` | ms | excitatory rise time constant |
| `τde` | `6ms` | ms | excitatory decay time constant |
| `τri` | `0.5ms` | ms | inhibitory rise time constant |
| `τdi` | `2ms` | ms | inhibitory decay time constant |
| `E_i` | `-75mV` | mV | inhibitory reversal potential |
| `E_e` | `0mV` | mV | excitatory reversal potential |
| `gsyn_e` | `1.0` | - | excitatory conductance scaling |
| `gsyn_i` | `1.0` | - | inhibitory conductance scaling |

```julia
using SpikingNeuralNetworks
SNN.@load_units
syn = SNN.DoubleExpSynapse(τre = 1ms, τde = 6ms, τri = 0.5ms, τdi = 2ms)
E = SNN.IF(N = 10, param = SNN.IFParameter(C = 281pF, gl = 40nS), synapse = syn)
```

**Integration:** forward Euler: the input is added to `he`/`hi`, then `ge += dt (-ge/τde + he)`, then `he` decays; the peak conductance of a unit weight depends on `dt`.

```@autodocs
Modules = [SNNModels]
Pages   = ["synapse/synapses/DoubleExpSynapse.jl"]
```

## Double-exponential current synapse

Same kinetics and integration as `DoubleExpSynapse`, but `ge` and `gi` are currents (pA) and
``I_{syn} = -(g_e - g_i)``. Fields: `τre = 1ms`, `τde = 6ms`, `τri = 0.5ms`, `τdi = 2ms`.

```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 10, param = SNN.IFParameter(C = 281pF, gl = 40nS),
           synapse = SNN.DoubleExpCurrentSynapse())
```

```@autodocs
Modules = [SNNModels]
Pages   = ["synapse/synapses/DoubleExpCurrentSynapse.jl"]
```

## Alpha-function current synapses

`AlphaCurrentSynapse` has any number of current-based receptors with alpha-function kinetics, `:r1 .. :rn` or names given by the
user. A connection selects a receptor by name (NEST `receptor_type` `k` is `:rk`). Weights are signed currents in pA: a weight
`w` peaks at `w` at `t = τ`. For receptor ``k``:

```math
\frac{dx_k}{dt} = -\frac{x_k}{\tau_k} + \frac{e}{\tau_k} \sum_s w_s\,\delta(t - t_s), \qquad
\frac{dI_k}{dt} = x_k - \frac{I_k}{\tau_k}, \qquad I_{syn} = -\sum_k I_k
```

**Integration:** exact propagation of ``(x_k, I_k)`` over the step and exact mean of the summed current over the step, which the
neuron uses as the synaptic current of the step.

```julia
using SpikingNeuralNetworks
SNN.@load_units
syn = SNN.AlphaCurrentSynapse(τ = [5.5ms, 8.5ms, 2.8ms, 5.8ms])     # the BMTK GLIF receptors 1..4
E = SNN.GLIF(N = 10, param = SNN.GLIFParameter(3), synapse = syn)
```

`τ` is a vector (one entry per receptor, the same for all neurons), a matrix `N x receptors` or an `Indexed` table (one row per
parameter set, shared with `GLIFParameter`); see [`GLIF`](glif.md). The coefficients are computed once per row and per `dt`.

`DoubleAlphaCurrentSynapse` has ports with a fast and a slow alpha function (the `glif_psc_double_alpha` kind of NEST). One weight
per port drives the fast function with weight ``w`` and the slow one with weight `amp_slow` ``w``; `τ_fast`, `τ_slow` and
`amp_slow` are per-port vectors, matrices `N x ports` or `Indexed` tables.

```julia
using SpikingNeuralNetworks
syn = SNN.DoubleAlphaCurrentSynapse(τ_fast = [2.0, 3.0], τ_slow = [8.0, 9.0], amp_slow = [0.5, 0.25], polarity = [:exc, :inh])
E = SNN.GLIF(N = 10, param = SNN.GLIFParameter(3), synapse = syn)
```

### Receptor matrix

The input buffers of the receptors (alpha receptors, double-alpha ports) are the rows of one `n x N` matrix, so the receptors of
a neuron are adjacent in memory. `receptor_matrix(population)` returns it (`nothing` for a synapse model that does not store its
receptors this way); the named buffers `:r1 .. :rn` are views of its rows. The multi-receptor `SpikingSynapse`
([Connections](connections.md)) writes into this matrix. `SpikingSynapse`, `PoissonStimulus`, `SpikeTimeStimulus` and
`PoissonStimulusLayer` type their target variable separately from the weights, so they accept such a row as target.

### Polarity

A receptor or port can be declared excitatory or inhibitory: `polarity = [:exc, :inh, ...]`, one entry per receptor. For
`AlphaCurrentSynapse` the form `exc = (names = ..., τ = ...), inh = (names = ..., τ = ...)` lists the two groups separately,
excitatory receptors first. A `SpikingSynapse` (also the multi-receptor form, per receptor) warns on a weight of the opposite
sign. With a polarity declared for every receptor, `monitor!(E, [:syn_curr_exc, :syn_curr_inh])` records the contributions of
the two groups to `syn_curr`.

```@autodocs
Modules = [SNNModels]
Pages   = ["synapse/synapses/AlphaCurrentSynapse.jl", "synapse/synapses/DoubleAlphaCurrentSynapse.jl"]
```

## Receptor-based synapses

A list of receptors (`Receptor`), each with its kinetics, reversal potential, peak conductance
``g_0`` and an optional NMDA magnesium block:

```math
\frac{dh_r}{dt} = -\frac{h_r}{\tau_r} + \alpha_r \sum_k w_k\,\delta(t - t_k), \qquad
\frac{dg_r}{dt} = -\frac{g_r}{\tau_d} + h_r, \qquad
\alpha_r = \frac{1}{\tau_r} - \frac{1}{\tau_d}
```

with ``g_{syn} = g_0\,\mathrm{norm\_synapse}(\tau_r, \tau_d)`` (a unit weight peaks at ``g_0`` nS) and
the conductance integrated exactly over one step (see [Receptor kinetics](#Receptor-kinetics)),

```math
I_{syn} = \sum_r g_{syn,r}\, g_r\,(V - E_{rev,r})\, B_r(V), \qquad
B_r(V) = \begin{cases} 1 & nmda_r = 0 \\
\left(1 + \frac{[\mathrm{Mg}]}{b}\, e^{k V}\right)^{-1} & \text{otherwise.} \end{cases}
```

``B`` (`nmda_gating`) is the magnesium block of Jahr and Stevens.

**Reference:** Jahr and Stevens (1990), Voltage dependence of NMDA-activated macroscopic conductances predicted by single-channel kinetics, J. Neurosci. 10:3178-3182,
[10.1523/JNEUROSCI.10-09-03178.1990](https://doi.org/10.1523/JNEUROSCI.10-09-03178.1990).

### `Receptor` fields

| Field | Default | Units | Meaning |
|:------|:--------|:------|:--------|
| `name` | `"Receptor"` | | label |
| `E_rev` | `0.0` | mV | reversal potential |
| `τr` | `-1.0` | ms | rise time constant (non-positive means unset) |
| `τd` | `-1.0` | ms | decay time constant (non-positive means unset) |
| `g0` | `0.0` | nS | peak conductance per unit weight |
| `nmda` | `0.0` | | non-zero enables the magnesium block |
| `target` | `:none` | | receptor group, used by `MultiReceptorSynapse` |

`Receptors(...)` builds a `ReceptorArray`.

### `NMDAVoltageDependency` fields

| Field | Default | Units | Meaning |
|:------|:--------|:------|:--------|
| `b` | `3.36` | mM | |
| `k` | `-0.077` | 1/mV | voltage sensitivity |
| `mg` | `1.0` | mM | extracellular magnesium concentration |
| `approx` | `256` | | exponential used in the block: `0` (exact), `32`, `64`, `256` |

Defaults from Eyal et al. (2018), Front. Cell. Neurosci. 12:181, [10.3389/fncel.2018.00181](https://doi.org/10.3389/fncel.2018.00181) (`SomaNMDA`, `EyalNMDA`).

### `ReceptorSynapse`

`glu` drives the receptors in `glu_receptors`, `gaba` those in `gaba_receptors`.

| Field | Default | Meaning |
|:------|:--------|:--------|
| `syn` | `SomaReceptors` | `ReceptorArray` |
| `NMDA` | `NMDAVoltageDependency()` | magnesium block |
| `glu_receptors` | `[1, 2]` | indices driven by `glu` |
| `gaba_receptors` | `[3, 4]` | indices driven by `gaba` |
| `exact` | `true` | exact kinetics; `false` selects the discrete update of the published code |
| `decay` | `64` | exponential approximation (`0`, `32`, `64`, `256`) of the discrete update; used only if `exact = false` |

#### Receptor kinetics

**Integration:** `ReceptorSynapse` and `MultiReceptorSynapse` (hence the soma and dendrites of `Tripod` and `BallAndStick`)
integrate the double exponential exactly over one step: `h += α w`, `g = e_d g + K h`, `h = e_r h`, with
``e_d = e^{-dt/\tau_d}``, ``e_r = e^{-dt/\tau_r}``, ``K = (e_d - e_r)/\alpha``. The peak conductance of a unit
weight is `g0` at any `dt` (on the time grid, at most 1e-3 below for the library receptors at `dt <= 0.2` ms).

!!! note "Implementation note"
    `exact = false` selects the discrete exponential-Euler update of the published Tripod code (with the exponential
    approximation `decay`); its peak is ``c(dt)\,g_0`` with
    ```math
    c(dt, \tau_r, \tau_d) = \frac{\alpha\, dt}{1 - e^{-\alpha\, dt}}, \qquad \alpha = \frac{1}{\tau_r} - \frac{1}{\tau_d}.
    ```
    `TripodSomaSynapsePaper`, `TripodDendSynapsePaper` and `TripodDendSynapsePaperMouse` use `exact = false`. `DoubleExpSynapse` and the other
    synapse models use forward Euler with unnormalised weights.

### `MultiReceptorSynapse`

Each receptor is driven by the input named by its `target`; a connection addresses a group by name.

```julia
using SpikingNeuralNetworks
SNN.@load_units
recs = SNN.Receptors(SNN.Receptor(E_rev = 0mV, τr = 0.5ms, τd = 3ms, g0 = 1nS, target = :AMPA),
                     SNN.Receptor(E_rev = -70mV, τr = 0.5ms, τd = 6ms, g0 = 1nS, target = :GABA))
P = SNN.IF(N = 10, param = SNN.IFParameter(C = 281pF, gl = 40nS),
           synapse = SNN.MultiReceptorSynapse(recs))
E = SNN.PoissonPopulation(N = 20, param = SNN.PoissonParameter(10Hz))
EP = SNN.SpikingSynapse(E, P, :AMPA; conn = (p = 0.5, μ = 1.0))
SNN.sim!([E, P], [EP]; duration = 100ms)
```

### Predefined receptor sets

`E_rev` in mV, time constants in ms, `g0` in nS.

| Name | Type | Receptors (E_rev, τr, τd, g0) | Indices |
|:-----|:-----|:------------------------------|:--------|
| `SomaReceptors` | `ReceptorArray` | AMPA (0, 1, 6, 0.7); NMDA (0, 1, 100, 0.15, block); GABAa (-70, 0.5, 10, 2.0); GABAb (-90, 30, 400, 0.006) | |
| `SomaSynapse` | `ReceptorSynapse` | `SomaReceptors`, `NMDA = SomaNMDA` (equal to `ReceptorSynapse()`) | glu `[1, 2]`, gaba `[3, 4]` |
| `TripodSomaSynapse` | `ReceptorSynapse` | AMPA (0, 0.25, 2.0, 0.73); GABAa (-75, 0.3, 15.0, 0.38); `NMDA = EyalNMDA` | glu `[1]`, gaba `[2]` |
| `TripodDendSynapse` | `ReceptorSynapse` | AMPA (0, 0.26, 2.0, 0.73); NMDA (0, 8, 35, 1.31, block); GABAa (-75, 4.8, 29, 0.27); GABAb (-90, 30, 400, 0.006); `NMDA = EyalNMDA` | glu `[1, 2]`, gaba `[3, 4]` |
| `TripodDendSynapseMouse` | `ReceptorSynapse` | `DuarteGluDend`: AMPA (0, 0.25, 2.0, 0.73), NMDA (0, 0.99, 100, 0.159, block); GABA as `TripodDendSynapse` | glu `[1, 2]`, gaba `[3, 4]` |
| `SomaNMDA`, `EyalNMDA` | `NMDAVoltageDependency` | `b = 3.36`, `k = -0.077`, `mg = 1` | |

The `Paper` variants of the Tripod sets have the same values with `exact = false`.

Sources: dendritic AMPA/NMDA, Eyal et al. (2018) (above); GABA, Miles et al. (1996), Differences between somatic and dendritic inhibition in the hippocampus,
Neuron 16:815-823, [10.1016/S0896-6273(00)80101-4](https://doi.org/10.1016/S0896-6273(00)80101-4); somatic AMPA and mouse dendritic receptors, Duarte and Morrison (2017),
bioRxiv, [10.1101/230821](https://doi.org/10.1101/230821).

```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 10, param = SNN.IFParameter(C = 281pF, gl = 40nS),
           synapse = SNN.ReceptorSynapse())          # AMPA + NMDA + GABAa + GABAb
syn = SNN.ReceptorSynapse(SNN.SomaReceptors, SNN.SomaNMDA; glu_receptors = [1], gaba_receptors = [3])
SNN.nmda_gating(-70.0f0, SNN.SomaNMDA)
```

```@autodocs
Modules = [SNNModels]
Pages   = ["synapse/receptors.jl", "synapse/receptor_types.jl", "synapse/synapses/ReceptorSynapse.jl"]
```

## Confavreux 2025 synapse

NMDA is a low-pass filtered copy of AMPA; no magnesium block.

```math
\frac{dg_{AMPA}}{dt} = -\frac{g_{AMPA}}{\tau_{AMPA}} + \sum_k w_k \delta(t - t_k), \qquad
\frac{dg_{GABA}}{dt} = -\frac{g_{GABA}}{\tau_{GABA}} + \sum_k w_k \delta(t - t_k), \qquad
\tau_{NMDA}\frac{dg_{NMDA}}{dt} = g_{AMPA} - g_{NMDA}
```
```math
I_{syn} = \left(\alpha\, g_{AMPA} + (1-\alpha)\, g_{NMDA}\right)(V - E_e) + g_{GABA}\,(V - E_i)
```

| Field | Default | Units | Meaning |
|:------|:--------|:------|:--------|
| `τAMPA` | `5ms` | ms | AMPA decay time constant |
| `τNMDA` | `100ms` | ms | NMDA filter time constant |
| `τGABA` | `10ms` | ms | GABA decay time constant |
| `E_i` | `-80mV` | mV | inhibitory reversal potential |
| `E_e` | `0mV` | mV | excitatory reversal potential |
| `α` | `0.23` | - | AMPA fraction of the excitatory conductance |

```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 10, param = SNN.IFParameter(C = 281pF, gl = 40nS),
           synapse = SNN.Confavreux2025Synapse())
```

**Integration:** forward Euler, in this order: `gAMPA += -dt gAMPA/τAMPA + glu`, `gGABA` likewise, `gNMDA += dt (gAMPA - gNMDA)/τNMDA`.

**Reference:** citation not recorded; the model is named after Confavreux et al. (2025).

```@autodocs
Modules = [SNNModels]
Pages   = ["synapse/synapses/Confraveux2025.jl"]
```

## Interface and generic functions

```@autodocs
Modules = [SNNModels]
Pages   = ["synapse/synapses.jl", "synapse/synaptic_targets.jl"]
```
