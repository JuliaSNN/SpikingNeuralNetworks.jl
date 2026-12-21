# Tutorial: AdEx firing patterns

This page reproduces the firing patterns of the adaptive exponential integrate-and-fire neuron in
Gerstner, Kistler, Naud and Paninski, *Neuronal Dynamics*, Chapter 6.2
([Adaptive Exponential Integrate-and-Fire](https://neuronaldynamics.epfl.ch/online/Ch6.S2.html)),
with the `AdEx` population. The step current is switched on and off by a `perturbation!` function
(see [Delayed current injection](../simulation.md#Delayed-current-injection-with-perturbation!)).

<!-- run: sequential -->

## Model and parameters

The book writes the model as

```math
\tau_m \frac{du}{dt} = -(u - u_{rest}) + \Delta_T \exp\!\left(\frac{u - \vartheta_{rh}}{\Delta_T}\right) - R\,w + R\,I,
\qquad
\tau_w \frac{dw}{dt} = a\,(u - u_{rest}) - w,
```

with ``w \to w + b`` and ``u \to u_r`` at each spike. This is the `AdEx` equation with
`El = u_rest`, `Vt = ϑ_rh`, `ΔT`, `Vr = u_r` and `R`, `τm`, `τw`, `a`, `b` unchanged (see
[`AdExParameter`](@ref) and [`AdEx`](@ref)). Fixed in all patterns (caption of Table 6.1):
`El = -70mV`, `R = 0.5GΩ`, `Vt = -50mV`, `ΔT = 2mV`, step current 65 pA (25 pA for "delayed").
Per pattern (Table 6.1):

| Pattern | τm (ms) | a (nS) | τw (ms) | b (pA) | u_r (mV) | I (pA) |
|---|---|---|---|---|---|---|
| Tonic | 20 | 0.0 | 30 | 60 | -55 | 65 |
| Adapting | 20 | 0.0 | 100 | 5 | -55 | 65 |
| Initial burst | 5 | 0.5 | 100 | 7 | -51 | 65 |
| Bursting | 5 | -0.5 | 100 | 7 | -46 | 65 |
| Irregular | 9.9 | -0.5 | 100 | 7 | -46 | 65 |
| Transient | 10 | 1.0 | 100 | 10 | -60 | 65 |
| Delayed | 5 | -1.0 | 100 | 10 | -60 | 25 |

Choices that are not in the book: no absolute refractory period (`PostSpike(τabs = 0ms)`, the
default is 2 ms), a spike is detected at 0 mV (library convention), the neuron starts at rest, and
the integration is forward Euler with the default step of 0.125 ms. The current is 0 before 20 ms,
equal to the table value until 520 ms, and 0 after. No parameter was tuned.

## Script

```julia
using SpikingNeuralNetworks
SNN.@load_units
using CairoMakie

# Current that is t0 .. t1 ms on, 0 elsewhere; written into `pop.I` before every step.
# `t` is the time since the start of this `sim!` call, `start_time` the model time at its start.
function pulse_current(pop, I; t0, t1)
    return function (; P, C, S, t, dt, start_time)
        now = start_time + t
        pop.I .= (t0 <= now < t1) ? I : 0pA
    end
end

# (name, τm (ms), a (nS), τw (ms), b (pA), Vr (mV), I (pA))   Table 6.1 of the book
patterns = [
    ("Tonic", 20.0, 0.0, 30.0, 60.0, -55.0, 65.0),
    ("Adapting", 20.0, 0.0, 100.0, 5.0, -55.0, 65.0),
    ("Initial burst", 5.0, 0.5, 100.0, 7.0, -51.0, 65.0),
    ("Bursting", 5.0, -0.5, 100.0, 7.0, -46.0, 65.0),
    ("Irregular (not reproduced)", 9.9, -0.5, 100.0, 7.0, -46.0, 65.0),
    ("Transient (not reproduced)", 10.0, 1.0, 100.0, 10.0, -60.0, 65.0),
    ("Delayed", 5.0, -1.0, 100.0, 10.0, -60.0, 25.0),
]

fig = Figure(size = (1000, 1300))
for (n, (name, τm, a, τw, b, Vr, I)) in enumerate(patterns)
    param = SNN.AdExParameter(
        R = 0.5GΩ, Vt = -50mV, ΔT = 2mV, El = -70mV,
        τm = τm * ms, Vr = Vr * mV, a = a * nS, b = b * pA, τw = τw * ms,
    )
    # no refractory period: the book model has none
    E = SNN.AdEx(; N = 1, param, spike = SNN.PostSpike(τabs = 0ms))
    E.v .= -70mV                                   # start at rest
    SNN.monitor!(E, [:v, :w, :fire], sr = 8kHz)
    model = SNN.compose(; E, silent = true)

    # step current of the book: on at 20 ms, off at 520 ms
    SNN.sim!(; model, duration = 600ms, perturbation! = pulse_current(E, I * pA; t0 = 20ms, t1 = 520ms))

    cell = fig[(n - 1) ÷ 2 + 1, (n - 1) % 2 + 1] = GridLayout()
    ax_v = Axis(cell[1, 1], title = name, ylabel = "V (mV)")
    ax_w = Axis(cell[2, 1], ylabel = "w (pA)", xlabel = "Time (s)")
    SNN.vecplot!(ax_v, E, :v, add_spikes = true, color = :black)
    SNN.vecplot!(ax_w, E, :w, color = :gray)
    rowsize!(cell, 2, Relative(0.3))
    hidexdecorations!(ax_v, grid = false)
    linkxaxes!(ax_v, ax_w)
end
save("adex_firing_patterns.png", fig)
```

![AdEx firing patterns: membrane potential and adaptation current](../assets/tutorials/adex_firing_patterns.png)

## What is reproduced

| Pattern | Result with the Table 6.1 values |
|---|---|
| Tonic | reproduced: ISI 54 ms, then 59 ms (constant) |
| Adapting | reproduced: ISI grows from 16 ms to 29 ms |
| Initial burst | reproduced: ISIs 3, 4, 6, 15 ms, then 37 ms |
| Bursting | reproduced: bursts of 4 spikes (ISI 1.4 to 2.1 ms) every 64 ms |
| Delayed | reproduced: first spike 148 ms after onset, then ISI 116 ms |
| Irregular | **not reproduced**: regular bursts of 5 spikes, periodic for dt = 0.125, 0.05 and 0.0125 ms |
| Transient | **not reproduced**: three fast spikes, then firing at about 12 Hz until the end of the step; the book shows the spikes stopping |

For the two patterns that fail, the panels show what the library gives with the table values. The
book states that irregular firing occupies a small region of the parameter space and the table
rounds `τm` to 9.9 ms; for the transient pattern the page does not give the current amplitude of
its figure (only "a strong step"), so the 65 pA of the table caption may not be the value used
there. With 65 pA the neuron fires; with 40 pA or less it does not fire at all (checked, not
shown). These properties are checked in `test/pop/adex_firing_patterns.jl` of SNNModels, where the
two failures are `@test_broken`.
