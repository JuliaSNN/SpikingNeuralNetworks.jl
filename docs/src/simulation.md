# Running simulations

```@meta
CurrentModule = SNNModels
```

After this page you can run a model with or without plasticity, continue a run, choose the time
step and the floating-point precision, use several threads, and save a model to disk.

## `sim!` and `train!`

```@example simulation
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 100)
EE = SNN.SpikingSynapse(E, E, :ge; conn = (p = 0.1, μ = 0.5nS), LTPParam = SNN.STDPGerstner())
drive = SNN.Stimulus(SNN.PoissonFixed(rate = 2kHz), E, :ge)
model = SNN.compose(; E, EE, drive, silent = true)

SNN.sim!(model, 500ms)                  # weights frozen
SNN.train!(model, 500ms)                # STDP changes EE.W
SNN.sim!(; model, duration = 1s)       # keyword form
SNN.get_time(model.time)                # 2000.0 (ms): runs continue from the current time
```

`sim!` and `train!` run the same step; only `train!` applies plasticity. Both accept the model
positionally (`sim!(model, duration)`) or as a keyword (`sim!(; model, duration)`). The time step
is the keyword `dt` (default `0.125ms`). Further keywords: `pbar = true` (progress bar), `perturbation!` (a function called before each step),
`neurons_per_thread` and `flush_subnormals` (below).

One step does, in this order:

<!-- norun -->
```julia
update_time!(T, dt)                       # the clock advances first
for s in stimuli;     stimulate!(s, s.param, T, dt); record!(s, T); end
for p in populations
    update_traces!(p, p.param, dt, T)     # train! only
    integrate!(p, p.param, dt)
    plasticity!(p, p.param, dt, T)        # train! only
    record!(p, T)
end
for c in connections
    update_traces!(c, c.param, dt, T)     # train! only
    forward!(c, c.param, dt, T)
    plasticity!(c, c.param, dt, T)        # train! only
    record!(c, T)
end
```

Input written by a connection in one step is integrated by its target in the next. The spike
list of a population is built once per step and shared by its connections and recorder, so a
custom component must not write `pop.fire` between `integrate!` and the end of the step. A step
that throws is a fatal error: build the model again.

## Time

The clock of a model is `model.time`. The time is the step counter times `dt`, computed in `Float64`, so
it is exact for any run length. `get_time` returns it in ms (`Float64`) and `get_step` the number of
steps (`Int`). Spike times and the times stored by the components are `Float64` too.

```@example simulation
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 100)
drive = SNN.Stimulus(SNN.PoissonFixed(rate = 2kHz), E, :ge)
param = SNN.SpikeTimeParameter([10ms, 30ms, 60ms], [1, 2, 3])
stim = SNN.SpikeTimeStimulus(E, :ge; param, conn = (p = 1.0, μ = 2.0))
SNN.monitor!(E, :fire)
SNN.monitor!(stim, :fire)
model = SNN.compose(; E, drive, stim, silent = true)
SNN.sim!(model, 1s; dt = 0.1ms)
SNN.get_time(model.time), SNN.get_step(model.time)    # (1000.0, 10000)
```

`reset_time!(model)` sets the time and the step counter to 0. What happened before keeps its age:
stored spike times, the recorded spikes and samples, and the last spikes of event-driven plasticity
move to times at or below 0, and no interval changes. Recording continues after the reset;
`clear_records!` starts a new recording instead. Periodic rules count steps from 0 again.

```@example simulation
SNN.reset_time!(model)
SNN.get_time(model.time)                                # 0.0
maximum(maximum, filter(!isempty, SNN.spiketimes(E)))   # 0.0 or below: the run before the reset
```

The spike list of a `SpikeTimeStimulus` applies again from its start after the reset. To skip spikes
or to mute the stimulus, set `next_index` after `reset_time!(model)`: the index of the next spike to
deliver, `-1` for none.

```@example simulation
stim.next_index[1] = 2           # skip the spike at 10 ms
SNN.sim!(model, 100ms; dt = 0.1ms)
SNN.spiketimes(stim; interval = 0:100ms)    # inputs 2 and 3 fire, input 1 does not
```

## Delayed current injection with `perturbation!`

`perturbation!` is called as `perturbation!(; P, C, S, t, dt, start_time)` before every step, with
`P`, `C`, `S` the vectors of populations, connections and stimuli. `t` is the time since the start
of the current `sim!` call, so the model time is `start_time + t`. Both are `Float64`; compare them with `Float64` thresholds. A function that writes a
current into `pop.I` switches it on at `t0` and off at `t1` without any change to the library;
the same call works across successive `sim!` calls because it uses the model time.

```@example simulation
using SpikingNeuralNetworks
SNN.@load_units

# Returns a perturbation function: current `I` between t0 and t1, zero elsewhere.
function pulse_current(pop, I; t0, t1)
    return function (; P, C, S, t, dt, start_time)
        now = start_time + t
        pop.I .= (t0 <= now < t1) ? I : 0pA
    end
end

E = SNN.AdEx(N = 1, param = SNN.AdExParameter(R = 0.5GΩ, τm = 20ms, a = 0nS, b = 5pA))
SNN.monitor!(E, [:v, :fire])
model = SNN.compose(; E, silent = true)
SNN.sim!(; model, duration = 600ms,
         perturbation! = pulse_current(E, 65pA; t0 = 100ms, t1 = 400ms))
st = SNN.spiketimes(E)[1]
extrema(st)   # all spike times lie between 100 ms and 400 ms
```

For a full firing-pattern example driven this way see the tutorial
[AdEx firing patterns](tutorials/adex_firing_patterns.md).

## Precision

Models run in `Float32` by default. Build the populations with `VFT = Vector{Float64}` for a
`Float64` model; connections and stimuli take the precision of the population they write into,
and `compose` gives the model a clock of the same type (the time itself is `Float64` in both). `float_type` returns the precision of any
component.

```@example simulation
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 100, VFT = Vector{Float64})
EE = SNN.SpikingSynapse(E, E, :ge; conn = (p = 0.1, μ = 0.5nS),
                        LTPParam = SNN.STDPGerstner(FT = Float64))
model = SNN.compose(; E, EE, silent = true)
SNN.train!(model, 100ms)
SNN.float_type(EE), SNN.float_type(model.time)    # (Float64, Float64)
```

A rule built in `Float32` is converted to the precision of its synapse but keeps its
`Float32`-rounded values; build it with `FT = Float64` for exact `Float64` parameters. Mixing a
`Float32` parameter object into a `Float64` population is an `ArgumentError`. A few components are
`Float32` only (see [Known limitations](#Known-limitations)).

## Threads

Threading is off by default. With several Julia threads (`julia -t 8`), switch it on for one run
with a chunk size, or let the library choose:

```@example simulation
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 4000)
drive = SNN.Stimulus(SNN.PoissonFixed(rate = 2kHz), E, :ge)
model = SNN.compose(; E, drive, silent = true)

SNN.sim!(model, 100ms; neurons_per_thread = 512)    # this run only
SNN.set_neurons_per_thread!(0)                      # off (the default)
nothing # hide
```

Results are bit-identical for every setting. Threading does not pay for small or cheap networks:
which parts run in parallel, how to tune it and when to use processes instead are on
[Threads and multicore](threads.md).

## Subnormal numbers

`sim!` and `train!` flush subnormal floating-point results to zero (`flush_subnormals = true`),
which keeps decaying variables of silent neurons and synapses from slowing the run down. Values
above `floatmin` are unaffected. Pass `flush_subnormals = false` for IEEE gradual underflow.

## Saving and loading

```@example simulation
using SpikingNeuralNetworks
E = SNN.IF(N = 10, name = "E")
model = SNN.compose(; E, silent = true)
dir = mktempdir()
SNN.save_model(; model, path = dir, name = "toy", info = (seed = 1,))
loaded = SNN.load_model(dir, "toy", (seed = 1,))
loaded.model.pop.E.N                    # 10
```

`info` is a `NamedTuple` of metadata that becomes part of the folder name. `load_model` and
`load_data` accept only files written with the current layout (otherwise an `ArgumentError`): rebuild
the model from its configuration and save it again.

## Known limitations

- `Float32` only: `HetRec` (refuses a `Float64` step), `CurrentStimulus`, `BalancedStimulus` and
  `Turnover` (refuse a `Float64` target).
- Delays are counted in steps: after a change of `dt` mid-run, spikes in flight are dropped (if the
  delay in steps changes) or keep their step count.
- A record closed by a plasticity switch is not reopened by a later switch (`clear_records!` first).
- Some components do per-step dense work: `iSTDPPotential`, `vSTDPDenseParameter`,
  `MarkramSTPParameterTimestep`, `ActivityDependentTurnover`, `AggregateScaling`.
- `Tripod` and `BallAndStick` reproduce the reference traces bit for bit only on x86-64 with FMA.

## API

```@autodocs
Modules = [SNNModels]
Pages   = ["time/clock.jl", "time/set_back.jl", "time/records_set_back.jl", "time/user_times.jl",
           "utils/threading.jl", "utils/threading_tuner.jl", "utils/subnormals.jl"]
```
