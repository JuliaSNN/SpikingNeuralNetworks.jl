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
equal to the table value until 520 ms, and 0 after. The table values are used as given, except for the
two patterns marked in the next section.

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
    ("Irregular (u_r = -47.5 mV, 3 s step in the search)", 9.9, -0.5, 100.0, 7.0, -47.5, 65.0),
    ("Transient (54 pA)", 10.0, 1.0, 100.0, 10.0, -60.0, 54.0),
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

| Pattern | Result |
|---|---|
| Tonic | reproduced with the table values: ISI 54 ms, then 59 ms (constant) |
| Adapting | reproduced with the table values: ISI grows from 16 ms to 29 ms |
| Initial burst | reproduced with the table values: ISIs 3, 4, 6, 15 ms, then 37 ms |
| Bursting | reproduced with the table values: bursts of 4 spikes (ISI 1.4 to 2.1 ms) every 64 ms |
| Delayed | reproduced with the table values: first spike 148 ms after onset, then ISI 116 ms |
| Irregular | reproduced with **u_r = -47.5 mV instead of -46 mV** (other values of the row unchanged) |
| Transient | reproduced with **54 pA instead of 65 pA** (other values unchanged), or with a = 1.7 nS instead of 1.0 nS at 65 pA |

For the last two rows the Table 6.1 values give another pattern with this library, and the values above
were found by the search in `docs/src/tutorials/adex_parameter_space.jl` (see the sections below). They
differ from the book; the book does not state the current of Fig. 6.9A, and for Fig. 6.5A it says only
that irregular firing occupies a small region of the parameter space. These properties are checked in
`test/pop/adex_firing_patterns.jl` of SNNModels.

![Transient and irregular patterns](../assets/tutorials/adex_irregular_transient.png)

## Transient firing

The script scans the step amplitude (40 to 400 pA, 30 values on a log grid; for R = 100 MOhm the grid is
5 times larger so that R I covers the same range), 1 s steps. Transient means at least 2 spikes in the first
100 ms of the step and none in the last 300 ms.

- Table 6.1 row, R = 500 MOhm: transient for steps of 52 to 56 pA (2 spikes, the second 25 to 60 ms after the
  first, then silence); one spike for 43 to 51 pA; no spike up to 40 pA; for 57 pA and above the neuron fires
  until the end of the step (6 spikes in 1 s at 57 pA, 14 spikes at 65 pA). The window is the same for `Float32`
  and `Float64` and for dt = 0.125, 0.025 and 0.005 ms. The 65 pA of the table caption is outside it.
- R = 100 MOhm (the value in the caption of Fig. 6.6): no transient response at any amplitude of the grid
  (a R = 0.1 is at the limit a R > tau_m / tau_w = 0.1 of the resonator condition).
- Neighbourhood (R = 500 MOhm, tau_m 9.5 to 10.5 ms, a 0.5 to 4 nS, b 0 to 30 pA, u_r -65 to -50 mV, 1 pA step grid): 943 of
  1512 parameter sets have a transient window. Its width grows with a: a = 1.0 nS gives 52 to 56 pA, 1.5 nS
  gives 55 to 66 pA, 1.7 nS gives 56.5 to 70 pA (3 spikes at 65 pA), 3 nS gives 62.5 to 95.5 pA. The window
  is the same for tau_m 9.5 to 10.5 ms and u_r -65 to -55 mV (51 to 56 pA at -50 mV). With the other values of the row, b = 0 gives
  46 to 55 pA (2 to 11 spikes), b = 5 pA 49 to 56 pA (2 to 4 spikes) and b = 15 pA 55 to 56 pA.
- Deviation from the book: the table row is transient only in a window of 4 pA just below the current at which the
  neuron starts to fire repetitively, not for "a strong step". A larger a (stronger coupling of the voltage to the
  adaptation) widens the window to include the 65 pA of the table. Whether the book used another a, another current or
  another R cannot be told from the page. A unit slip in a (nS against R w) is not supported: the units of the library are consistent
  (R in GOhm, a in nS, w in pA), and a factor 1.7 in a is not a power of ten.

## Irregular firing

3 s step, ISIs after the first 500 ms. Irregular: at least 40 spikes, CV of the ISIs above 0.3 and no cycle
(largest autocorrelation of the ISI sequence at lags 1 to 30 below 0.8).

- Table 6.1 row (u_r = -46 mV, tau_m 9.9 ms, 65 pA): periodic bursts of 5 spikes (6 distinct ISIs, CV 1.65, autocorrelation 0.97).
  The same for tau_m = 10 ms.
- Grid around the row (tau_m 9.5 to 10.5 ms, a -0.6 to -0.4 nS, b 6 to 8 pA, u_r -48 to -44 mV, 5 values each, current 50 to 80 pA
  in steps of 5 pA; 4375 points): 339 (8 %) are irregular, almost all of them for u_r = -47 mV and -47.5 mV, interleaved with periodic points: a small patchy region
  inside the bursting region, as in the book.
- Scan of u_r in steps of 0.25 mV with the other values of the row: irregular for u_r = -47.5 mV and -47.0 mV only;
  periodic for -47.25, -46.75 and the other values.
- u_r = -47.5 mV, tau_m = 9.9 ms, 65 pA over 20 s: 1168 spikes, CV 0.59, 217 distinct ISIs, autocorrelation 0.32 (Float32, dt = 0.125 ms).
  Still irregular for Float32 and Float64 and dt = 0.05, 0.025 and 0.005 ms (CV 0.59 to 0.69, autocorrelation up to 0.74).
  u_r = -47.0 mV is irregular only for some integrators (periodic with Float32 dt = 0.05 ms), so it is not used.
- Sensitivity to the initial condition: a change of 1e-9 mV in v(0) gives spike times that differ by 0.6 ms at the 50th spike,
  8 ms at the 100th and 20 ms at the 200th: the response is chaotic, as the book says.
- Deviation from the book: u_r = -47.5 mV instead of -46 mV. The location of the patches depends on the integrator (the same parameters
  are irregular or periodic for different dt), so the exact table value cannot be expected to give the pattern.

## Parameter space of u_r and b (Fig. 6.6)

Step of twice the rheobase current, 3 s, `Float64` and dt = 0.05 ms, a = 0.001 nS, grid of 81 values of u_r
(-60 to -40 mV) by 101 values of b (0 to 100 pA). Parameters of the caption of Fig. 6.6: tau_m = 10 ms, R = 100 MOhm
(not the tau_m = 5 ms, R = 500 MOhm of the Table 6.1 rows); panel A tau_w = 100 ms, panel B tau_w = 5 ms. The rheobase
is found by bisection on the step amplitude (first spike within 2 s) and equals 180.03 pA, the analytic value
(theta_rh - u_rest - Delta_T) / R = 180 pA; it does not depend on u_r and b, so it is computed once per panel and the step is 360.06 pA.

![AdEx parameter space of u_r and b](../assets/tutorials/adex_parameter_space.png)

Classes, from the ISIs after the first 1 s of the step: tonic (ISIs constant within 5 % after the first), adapting (ISIs
lengthen, first ISI at least 25 % of the steady one, then constant), initial burst (first ISI below 25 % of the steady one,
then constant), bursting (the ISIs repeat with a period of up to 15 ISIs, longest over shortest above 3), irregular (no
cycle, CV above 0.3, autocorrelation below 0.8), other (everything else, including reset potentials above the exponential
threshold where the neuron fires again within 0.5 ms). These thresholds are my choice; the book does not give them.

Counts of the 8181 points: panel A: tonic 74, adapting 2467, initial burst 2825, bursting 1400, irregular 32, other 1383;
panel B: tonic 4577, adapting 2292, other 1312, and no initial burst, bursting or irregular point.

- Panel A has the book's sequence from low to high u_r and b: tonic (b = 0), adapting, initial burst, bursting; irregular firing is
  found as a few small patches in the bursting region and next to its lower border (u_r -47.5 to -43 mV, b 10 to 50 pA).
  It is not a separate large region.
- Panel B (tau_w = 5 ms) has only tonic and adapting firing; I did not find the other classes there, and I cannot tell from the
  text of the page whether the book's panel B has them (not checked further, for example with the other caption values).
- The scattered "other" points at high u_r are mixed patterns (for example adapting with a few long pauses) that the classifier does not label.
