# Connections

```@meta
CurrentModule = SNNModels
```

A connection links a presynaptic population to a target variable of a postsynaptic one. Weights
have the units of the target (nS for conductances, pA for currents) and the precision of the target
population. Plasticity: [Plasticity rules](plasticity_rules.md), [Metaplasticity](metaplasticity.md).

| Connection | Reference | Integration |
|:-----------|:----------|:------------|
| `SpikingSynapse` | none | event-driven: the increment of a spike is added to the target at the spike step, or `ceil(delay / dt)` steps later |
| `RateSynapse` | none | per-step update under `train!` |
| `SpikeRateSynapse` | none | spikes of a spiking population added to the input of a rate population, `W/dt` per spike |
| `RateSpikeSynapse` | none | expected input of Poisson trains with the rates of a `SigmoidRate` population, `dt Σ_j W_ij r_j` per step |
| `FLSynapse`, `FLSparseSynapse` | Sussillo and Abbott (2009), Neuron 63:544-557, [10.1016/j.neuron.2009.07.018](https://doi.org/10.1016/j.neuron.2009.07.018) | recursive least squares, one update per step |
| `PINningSynapse`, `PINningSparseSynapse` | Rajan, Harvey and Tank (2016), Neuron 90:128-142, [10.1016/j.neuron.2016.02.009](https://doi.org/10.1016/j.neuron.2016.02.009) | recursive least squares, one update per step |

## SpikingSynapse

Sparse `N_post x N_pre` connection between spiking populations:

```math
g_i \leftarrow g_i + \sum_{j \,:\, \text{fire}_j} W_{ij}\,\rho_{ij}
```

``g`` is the target selected by `sym` (and `comp`), ``W`` the weight, ``\rho`` the short-term
efficacy (1 without a short-term rule).

### Connectivity: `conn`

A `NamedTuple` of `sparse_matrix` options, or an `N_post x N_pre` matrix:

| Key | Default | Meaning |
|:----|:--------|:--------|
| `p` or `ρ` | required (exactly one) | connection probability / density in [0, 1] |
| `μ` | `1` | location parameter of the weight distribution (sign flips all weights) |
| `σ` | `0` | scale parameter of the weight distribution |
| `dist` | `:Normal` | name of a two-parameter `Distributions` type, called as `dist(abs(μ), σ)` |
| `rule` | `:Fixed` | connectivity rule, see below |
| `γ`, `kmin` | `-1` | shape and scale of the Pareto out-degree distribution (`:PowerLaw` only) |

| `rule` | Structure |
|:-------|:----------|
| `:Fixed`, `:FixedIn` | each postsynaptic neuron receives exactly ``K = N_{pre} - \mathrm{round}((1-p) N_{pre})`` inputs, drawn without replacement |
| `:FixedOut` | each presynaptic neuron projects to exactly ``K = N_{post} - \mathrm{round}((1-p) N_{post})`` targets |
| `:Bernoulli` | each pair is connected independently with probability ``p`` |
| `:PowerLaw` | out-degree ``\min(\mathrm{round}(k), N_{post}-1)``, ``k \sim \mathrm{Pareto}(\gamma, k_{min})`` |

Draws ``\le 0`` are removed, so with `σ > 0` degrees can be lower than ``K``.

### Delays

With `delay_dist`, one delay ``d_{ij}`` (ms) is drawn per synapse; the increment arrives
``\lceil d_{ij}/dt \rceil`` steps after the spike. A delay common to all synapses without plasticity
reads `W` at arrival.

### Example

```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 400)
I = SNN.IF(N = 100)
EE = SNN.SpikingSynapse(E, E, :ge; conn = (p = 0.1, μ = 2.0))
EI = SNN.SpikingSynapse(E, I, :ge; conn = (p = 0.2, μ = 3.0, σ = 0.5, rule = :Bernoulli))
IE = SNN.SpikingSynapse(I, E, :gi; conn = (p = 0.2, μ = 5.0),
                        LTPParam = SNN.iSTDPRate(r = 5Hz))
II = SNN.SpikingSynapse(I, I, :gi; conn = (p = 0.2, μ = 5.0),
                        delay_dist = SNN.SNNModels.Uniform(1ms, 2ms))
model = SNN.compose(; E, I, EE, EI, IE, II)
SNN.sim!(model; duration = 100ms)     # weights frozen
SNN.train!(model; duration = 100ms)   # iSTDP updates IE
size(SNN.matrix(IE))                  # (400, 100): N_post x N_pre
```

### Multi-receptor `SpikingSynapse`

One connection object per (presynaptic, postsynaptic) population pair can carry every receptor of the target, with a receptor index
and a delay per synapse. The target must store its receptors as one matrix (`receptor_matrix(post)`, for example a population with
`AlphaCurrentSynapse` or `DoubleAlphaCurrentSynapse`); receptor `k` is row `k` of that matrix.

```julia
using SpikingNeuralNetworks
SNN.@load_units
syn = SNN.AlphaCurrentSynapse(τ = [2.0, 5.0, 8.0])
E = SNN.GLIF(N = 20, param = SNN.GLIFParameter(1), synapse = syn)
P = SNN.PoissonPopulation(N = 10, param = SNN.PoissonParameter(10Hz))
# three synapses from presynaptic neuron 1: receptors 1 and 3 on neuron 5 (two separate synapses), receptor 2 on neuron 7
dt = 0.25
c = SNN.SpikingSynapse(P, E; i = [5, 5, 7], j = [1, 1, 1], w = [10.0, -4.0, 6.0], receptor = [1, 3, 2],
                       delaytime = [1, 4, 8] .* dt)
```

| Form | Call |
|:-----|:-----|
| edge list | `SpikingSynapse(pre, post; i, j, w, receptor, delaytime)` |
| sparse matrix | `SpikingSynapse(pre, post, sym, comp; conn::SparseMatrixCSC, receptor, delay_dist)` |

- Repeated (post, pre) pairs stay separate synapses; autapses are kept.
- Delays are queued by arrival step, so a step costs the synapses emitted and arriving, not a pass over the receptor matrix. The
  sums equal those of one single-receptor object per receptor, bit for bit, also threaded.
- No plasticity: a learning rule gives an `ArgumentError`.
- A weight of the sign opposite to the declared polarity of a receptor gives a warning (see [Polarity](synapses.md#Polarity)).

## Sparse storage and connectivity helpers

Storage of sparse connections (`dsparse`):

| Field | Content |
|:------|:--------|
| `colptr` | CSC column pointers: synapses of presynaptic neuron `j` are `colptr[j]:colptr[j+1]-1` |
| `I`, `J` | postsynaptic and presynaptic neuron of every synapse (CSC order) |
| `W` | weights in CSC order (all per-synapse arrays use this order) |
| `rowptr` | row pointers of the transposed matrix: positions `rowptr[i]:rowptr[i+1]-1` |
| `index` | map from row-major position to CSC position |

| Function | Returns |
|:---------|:--------|
| `matrix(c)`, `matrix(c, sym)` | `N_post x N_pre` sparse matrix of `W` or of the per-synapse field `sym` |
| `matrix_record(c, sym, t)` | matrix of the recorded field `sym` at time `t` (or a 3-d array for a vector of times) |
| `presynaptic(c[, i])`, `postsynaptic(c[, j])` | input neurons of `i` / target neurons of `j` |
| `presynaptic_idxs(c, i)` | row-major positions of the inputs of `i` (index `c.index` with them) |
| `postsynaptic_idxs(c, j)` | CSC positions of the synapses of `j` (index `c.W` with them) |
| `indices(c, js, is)` | CSC positions of the synapses from `js` to `is` |
| `update_weights!(c, j, i, w)` | set the weight of existing synapses |
| `connect!(c, j, i, μ)` | set or create the synapse `j -> i` and rebuild the storage |
| `update_sparse_matrix!(c[, W])` | rebuild the storage from `W` or from `c.I`, `c.J`, `c.W` |

`J`, `index` and `ρ` of a `SpikingSynapse` may be empty: call `SNN.SNNModels.ensure_transpose!(c)`
before reading `J`/`index`, read `ρ` with `SNN.SNNModels.efficacy(c)`.

```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 50)
I = SNN.IF(N = 20)
EI = SNN.SpikingSynapse(E, I, :ge; conn = (p = 0.2, μ = 2.0))
inputs_of_1 = SNN.SNNModels.presynaptic(EI, 1)
w_in_1 = EI.W[EI.index[SNN.SNNModels.presynaptic_idxs(EI, 1)]]
targets_of_1 = SNN.SNNModels.postsynaptic(EI, 1)
SNN.SNNModels.update_weights!(EI, 1, targets_of_1[1], 4.0f0)
w = SNN.SNNModels.sparse_matrix(100, 40; p = 0.1, rule = :PowerLaw, γ = 2.0, kmin = 2)
```

## RateSynapse

Sparse connection between rate populations, ``W = \mu X / \sqrt{p N_{pre}}`` (``X`` sparse standard normal).

```math
g_i \leftarrow g_i + \sum_j W_{ij}\, r_j
```

Under `train!`:

```math
\Delta_j = \eta\left(r_j - \sum_i r_i W_{ij}\right), \qquad W_{ij} \leftarrow W_{ij} + r_i\,\Delta_j
```

with ``\eta`` = `lr` (once per step).

| Keyword | Default | Meaning |
|:--------|:--------|:--------|
| `μ` | `0.0` | weight scale |
| `p` | `0.0` | density in `(0, 1]` |
| `conn` | `nothing` | explicit weight matrix, size `N_post x N_pre` (`μ` and `p` must then be 0; another size is a `DimensionMismatch`) |
| `param` | `RateSynapseParameter(lr = 1e-3)` | learning rate |

The connection takes the floating-point precision of its target; the presynaptic and postsynaptic populations must have the same
precision (`ArgumentError` otherwise). The target of a rate connection is `post.g`, the input of the step; with `SigmoidRate`
targets see [Rate models](rate_models.md).

```julia
using SpikingNeuralNetworks
SNN.@load_units
R = SNN.Rate(N = 100)
RR = SNN.RateSynapse(R, R; μ = 1.0, p = 0.2)
SNN.train!([R], [RR]; duration = 10ms)
A, B = SNN.Rate(N = 2), SNN.Rate(N = 2)
AB = SNN.RateSynapse(A, B; conn = [0.5 -1.0; 0.0 2.0])    # explicit weights
```

## SpikeRateSynapse and RateSpikeSynapse

Both couple a rate population and a spiking population, one in each direction, and are exported. With `SigmoidRate` they build networks that mix rate and spiking populations.

`SpikeRateSynapse(pre, post; conn)` goes from a spiking population to a rate population: each spike of weight ``W_{ij}`` adds
``W_{ij}/dt`` to `post.g[i]`, a delta input of integral ``W_{ij}``. A `SigmoidRate` state `x` jumps by ``W_{ij}/\tau``, a `Rate` or
`WilsonCowan` state by ``W_{ij}``. Weights are an explicit matrix `conn` (`N_post x N_pre`) or random as for `RateSynapse`. No
learning rule.

`RateSpikeSynapse(pre::SigmoidRate, post, sym, comp = nothing; conn)` goes from a rate population to a synaptic target of a spiking
population (`IF` receptors, dendrites of `Tripod`, `Multipod` and `BallAndStick`, `Identity`):

```math
g_i \leftarrow g_i + dt \sum_j W_{ij}\, r_j
```

``r_j`` is the rate of `pre` in kHz and ``W_{ij}`` has the meaning of the weight of a `SpikingSynapse`: the target receives the
expected input of Poisson trains of rates ``r_j``. The input is deterministic, the mean of the Poisson input without its
fluctuations. `conn` is a matrix or the `SpikingSynapse` connectivity `NamedTuple` (e.g. `(p = 1.0, μ = 24nS)`); a matrix of another
size raises a `DimensionMismatch`, a presynaptic population that is not a `SigmoidRate` an `ArgumentError` (the output of `Rate` is a
`tanh`, not a rate). Negative weights are accepted as for `SpikingSynapse`: inhibition onto a conductance target goes through `:gi`.

Conventions shared by the rate connections (time in ms, rates in kHz):

- into a rate unit, one weight means the same input from a rate (`RateSynapse`: ``W_{ij} r_j``) and from a spike train
  (`SpikeRateSynapse`: ``W_{ij} S_j(t)``, time average ``W_{ij} \nu_j``), so a rate model with weights ``W`` is the mean field of
  the same weights on spikes;
- into a spiking target, the weight of a `RateSpikeSynapse` is the per-spike increment of a `SpikingSynapse`; the connection adds
  its expected value ``dt \sum_j W_{ij} r_j`` per step.

Mean conductance of an `IF` target with a constant rate ``r``: ``W r \tau_e`` in continuous time; with the forward-Euler synapse
updates ``W r (\tau_e - dt)`` for `SingleExpSynapse` and ``W r\, \tau_{re} \tau_{de}`` for `DoubleExpSynapse` (its kernel is not
normalised). The input written in a step is used by the target in the next step.

Setting up a coupled network and its measured limits: [Coupled rate and spiking areas](multiscale.md).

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

## FLSynapse (FORCE learning)

Dense rate connection with a readout ``z = w^\top r`` fed back through ``u``, trained by
recursive least squares towards the target `c.f` (Sussillo and Abbott 2009, see the table above):

```math
q = P\, r, \qquad g = W r + z\, u, \qquad
C = \frac{1}{1 + q^\top r}, \qquad w \leftarrow w + C (f - z)\, q, \qquad
P \leftarrow P - C\, q\, q^\top
```

| Keyword | Default | Meaning |
|:--------|:--------|:--------|
| `μ` | `1.5` | gain: ``W_{ij} = \mu\,\xi_{ij}/\sqrt{N_{pre}}``, ``\xi \sim \mathcal{N}(0,1)`` |
| `α` | `1` | ``P = \alpha \mathbb{1}`` at start |
| `p` | `0.0` | unused (dense matrix) |

```julia
using SpikingNeuralNetworks
SNN.@load_units
R = SNN.Rate(N = 100)
F = SNN.FLSynapse(R, R; μ = 1.5)
T = SNN.SNNModels.Time()
for k in 1:800                          # 100 ms at dt = 0.125 ms
    F.f = sin(2π * k * 0.125 / 20)      # target: 50 Hz sine
    SNN.train!([R], [F], SNN.SNNModels.AbstractStimulus[], 0.125f0, T)
end
```

## PINningSynapse

Dense rate connection whose recurrent weights learn the targets ``f_i`` (Rajan, Harvey and Tank 2016, see the table above):

```math
q = P\, r, \qquad g = W r, \qquad C = \frac{1}{1 + q^\top r}, \qquad
W \leftarrow W + C (f - g)\, q^\top, \qquad P \leftarrow P - C\, q\, q^\top
```

```julia
using SpikingNeuralNetworks
SNN.@load_units
R = SNN.Rate(N = 100)
P = SNN.PINningSynapse(R, R; μ = 1.5)
P.f .= 0.1f0
SNN.train!([R], [P]; duration = 10ms)
```

## Non-exported connection types

| Type | Description |
|:-----|:------------|
| `FLSparseSynapse` | sparse FORCE learning (`p` in `(0, 1]`); runs under `sim!`/`train!` |
| `PINningSparseSynapse` | sparse PINning (`p` in `(0, 1]`); runs under `sim!`/`train!` |

## EmptySynapse

A connection that does nothing; the default connection list of `sim!`/`train!`.

```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 10)
SNN.sim!([E], [SNN.EmptySynapse()]; duration = 10ms)
```

## API

```@autodocs
Modules = [SNNModels]
Pages   = ["connections/connections.jl", "connections/empty.jl", "connections/spiking_synapse.jl", "connections/multi_receptor_synapse.jl"]
```

### Connectivity and sparse storage

```@autodocs
Modules = [SNNModels]
Pages   = ["utils/sparse_matrix.jl"]
```

### Rate connections

```@autodocs
Modules = [SNNModels]
Pages   = ["connections/rate_synapse.jl", "connections/fl_synapse.jl", "connections/fl_sparse_synapse.jl", "connections/pinning_synapse.jl", "connections/pinning_sparse_synapse.jl", "connections/spike_rate_synapse.jl", "connections/rate_spike_synapse.jl"]
```
