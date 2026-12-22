"""
adex_parameter_space.jl

Search of the "irregular" and "transient" firing patterns and map of the (u_r, b) parameter space
of the adaptive exponential integrate-and-fire neuron (AdEx), after Gerstner, Kistler, Naud,
Paninski, "Neuronal Dynamics", Chapter 6.2 (Table 6.1, Figs. 6.5, 6.6, 6.9).
Page that describes the results: `docs/src/tutorials/adex_firing_patterns.md`.

Inputs
  none (all parameters are in this file, in the `BOOK` and `SCAN` constants).

Outputs
  - docs/src/assets/tutorials/adex_parameter_space.png      phase diagram, two panels (Fig. 6.6)
  - docs/src/assets/tutorials/adex_irregular_transient.png  traces of the two patterns found
  - docs/cache/adex_parameter_space/*.csv                   results of the scans (git-ignored);
    a scan is recomputed only if its file is missing or `ADEX_RECOMPUTE=1` is set.

Usage
  julia --project=docs -t 1 docs/src/tutorials/adex_parameter_space.jl

Method
  The scans need about 10^7 simulations of 1 to 3 s, far more than `sim!` runs comfortably, so they
  use a scalar copy of the `AdEx` update (`adex_spikes`, same equations, same order of the steps,
  same spike convention). `check_replica` compares it with the library on four patterns and the
  figures of the final candidates are made with the library itself.
"""

using SpikingNeuralNetworks
SNN.@load_units
using CairoMakie
using DelimitedFiles
using Statistics

# ── Paths and constants ─────────────────────────────────────────────────────

const OUT_DIR = joinpath(@__DIR__, "..", "assets", "tutorials")
const CACHE_DIR = joinpath(@__DIR__, "..", "..", "cache", "adex_parameter_space")
const RECOMPUTE = get(ENV, "ADEX_RECOMPUTE", "0") == "1"

# Table 6.1 of the book, rows "irregular" and "transient" (tau_w = 100 ms, R = 500 MOhm, 65 pA)
const BOOK = (
    irregular = (τm = 9.9, a = -0.5, τw = 100.0, b = 7.0, Vr = -46.0, I = 65.0),
    transient = (τm = 10.0, a = 1.0, τw = 100.0, b = 10.0, Vr = -60.0, I = 65.0),
)

# ── Scalar copy of the AdEx update ──────────────────────────────────────────

"""
    adex_spikes(T; τm, a, τw, b, Vr, R, I, dur, ton = 0, toff = Inf, dt = 0.125, v0 = nothing)

Spike times (ms) of one AdEx neuron (u_rest = -70 mV, theta_rh = -50 mV, Delta_T = 2 mV, no refractory
period) driven by a step current `I` (pA) between `ton` and `toff` (ms), for `dur` ms. Units: `R` in GΩ,
`a` in nS, `b` in pA, voltages in mV. `T` is the float type of the state (`Float32` as the library).
It is the update of `SNNModels.update_neuron!` for `AdEx`: reset of the previous step, `w` with the old
`v`, `v` with the new `w`, spike when `v >= 0`, `w += b`; the spike time is the end of the step.
"""
function adex_spikes(::Type{T}; τm, a, τw, b, Vr, R, I, dur, ton = 0.0, toff = Inf, dt = 0.125,
                     v0 = nothing, El = -70.0, Vt = -50.0, ΔT = 2.0) where {T}
    τm, a, τw, b, Vr, R, El, Vt, ΔT, dtT = T.((τm, a, τw, b, Vr, R, El, Vt, ΔT, dt))
    v = v0 === nothing ? El : T(v0)
    w = zero(T)
    fired = false
    nsteps = round(Int, dur / dt)
    step_on = round(Int, ton / dt)
    step_off = isfinite(toff) ? round(Int, toff / dt) : nsteps + 1
    spikes = Float64[]
    for k in 1:nsteps
        Ik = (step_on <= k - 1 < step_off) ? T(I) : zero(T)
        vi = fired ? Vr : v                                           # reset after the spike of the previous step
        w1 = w + dtT * (a * (vi - El) - w) / τw
        v1 = vi + dtT * (-(vi - El) + ΔT * exp((vi - Vt) / ΔT) - R * w1 + R * Ik) / τm
        fired = v1 >= 0
        v = fired ? T(20) : v1
        w = fired ? w1 + b : w1
        fired && push!(spikes, k * dt)
    end
    return spikes
end

# ── The library on the same problem ─────────────────────────────────────────

"""
    library_run(; τm, a, τw, b, Vr, I, R = 0.5, t_on = 20, t_off = 520, duration = 600, dt = 0.125f0, record = false)

Same neuron and step as `adex_spikes`, simulated with the `AdEx` population and `sim!` (current switched
by a `perturbation!` function). Returns the spike times (ms), and the population if `record = true`
(then `v` and `w` are monitored at 8 kHz).
"""
function library_run(; τm, a, τw, b, Vr, I, R = 0.5, t_on = 20.0, t_off = 520.0, duration = 600.0,
                     dt = 0.125f0, record = false)
    param = SNN.AdExParameter(
        R = R * GΩ, Vt = -50mV, ΔT = 2mV, El = -70mV,
        τm = τm * ms, Vr = Vr * mV, a = a * nS, b = b * pA, τw = τw * ms,
    )
    E = SNN.AdEx(; N = 1, param, spike = SNN.PostSpike(τabs = 0ms))
    E.v .= -70mV                                       # start at rest, the default is random
    record ? SNN.monitor!(E, [:v, :w, :fire], sr = 8kHz) : SNN.monitor!(E, [:fire], sr = 8kHz)
    model = SNN.compose(; E, silent = true)
    step_current!(; P, C, S, t, dt, start_time) = (E.I .= (t_on <= start_time + t < t_off) ? I * pA : 0pA)
    SNN.sim!(; model, duration = duration * ms, dt, perturbation! = step_current!)
    times = Float64.(SNN.spiketimes(E)[1])
    return record ? (times, E) : times
end

# The scalar copy must give the library's spike trains (Float32, dt = 0.125 ms) up to one step.
function check_replica()
    cases = (
        (τm = 20.0, a = 0.0, τw = 30.0, b = 60.0, Vr = -55.0, I = 65.0),      # tonic
        (τm = 5.0, a = -0.5, τw = 100.0, b = 7.0, Vr = -46.0, I = 65.0),      # bursting
        (τm = 10.0, a = 1.0, τw = 100.0, b = 10.0, Vr = -60.0, I = 54.0),     # transient found below
        (τm = 9.9, a = -0.5, τw = 100.0, b = 7.0, Vr = -47.5, I = 65.0),      # irregular found below
    )
    for p in cases
        ref = library_run(; p..., t_on = 20.0, t_off = 3020.0, duration = 3100.0)
        mine = adex_spikes(Float32; p..., R = 0.5, ton = 20.0, toff = 3020.0, dur = 3100.0)
        same = length(ref) == length(mine) && all(abs.(ref .- mine) .<= 0.125 + 1e-6)
        println("replica check, ", p, ": ", length(ref), " spikes, ", same ? "identical" : "DIFFERENT")
        same || error("the scalar copy of AdEx does not match the library")
    end
end

# ── Spike train measures ────────────────────────────────────────────────────

# transient: at least 2 spikes in the first 100 ms of the step and none in the last 300 ms of it
is_transient(spikes; ton, dur) =
    count(t -> ton < t <= ton + 100, spikes) >= 2 && !any(t -> t > ton + dur - 300, spikes)

# ISI statistics after `skip` ms of the step: number of spikes, CV, number of distinct ISIs (at the
# resolution `dt`) and the largest autocorrelation of the ISI sequence for lags 1..`maxlag`.
function isi_stats(spikes; ton, skip = 500.0, dt = 0.125, maxlag = 30)
    kept = filter(>(ton + skip), spikes)
    length(kept) < 41 && return (n = length(kept), cv = NaN, ndist = 0, acmax = NaN)
    isi = diff(kept)
    centred = isi .- mean(isi)
    denom = sum(abs2, centred)
    acs = [sum(centred[1:(end - l)] .* centred[(1 + l):end]) / denom for l in 1:maxlag]
    return (n = length(kept), cv = std(isi) / mean(isi), ndist = length(unique(round.(Int, isi ./ dt))),
            acmax = maximum(acs))
end

# irregular: at least 40 spikes, CV > 0.3 and no cycle in the ISI sequence (autocorrelation < 0.8)
is_irregular(s) = s.n >= 41 && s.cv > 0.3 && s.acmax < 0.8

# ── Cache of the scans ──────────────────────────────────────────────────────

# Table of numbers with a header line, stored as CSV in the git-ignored cache folder. `compute()`
# returns `(header, matrix)` and is called only if the file is missing or `ADEX_RECOMPUTE=1`.
function cached_table(name, compute)
    path = joinpath(CACHE_DIR, name * ".csv")
    if !RECOMPUTE && isfile(path)
        data, header = readdlm(path, ','; header = true)
        return vec(String.(header)), Float64.(data)
    end
    header, data = compute()
    mkpath(CACHE_DIR)
    open(io -> (println(io, join(header, ',')); writedlm(io, data, ',')), path, "w")
    return header, data
end

# ── 1. Transient pattern ────────────────────────────────────────────────────

const STEP_TRANSIENT = 1000.0     # ms, length of the step used for the transient search
const TON = 20.0                  # ms, step onset

transient_spikes(p, I, R) = adex_spikes(Float32; p..., R, I, ton = TON, toff = TON + STEP_TRANSIENT,
                                         dur = TON + STEP_TRANSIENT + 100.0)

# Amplitude scan (log grid, 30 values) of the Table 6.1 row, for R = 500 and 100 MOhm. For R = 100 MOhm
# the grid is multiplied by 5 so that R * I covers the same voltages.
function transient_amplitude_scan()
    base = (τm = BOOK.transient.τm, a = BOOK.transient.a, τw = BOOK.transient.τw,
            b = BOOK.transient.b, Vr = BOOK.transient.Vr)
    rows = Vector{Float64}[]
    for R in (0.5, 0.1), I0 in exp.(range(log(40), log(400), length = 30))
        I = I0 * 0.5 / R
        sp = transient_spikes(base, I, R)
        push!(rows, [R, I, length(sp), count(t -> t <= TON + 100, sp), count(t -> t > TON + STEP_TRANSIENT - 300, sp),
                     is_transient(sp; ton = TON, dur = STEP_TRANSIENT)])
    end
    return ["R_GOhm", "I_pA", "n_spikes", "n_first100ms", "n_last300ms", "transient"], reduce(hcat, rows)'
end

# Neighbourhood of the Table 6.1 row: for each (R, τm, a, b, u_r) the range of step amplitudes (1 pA
# grid, scaled by 0.5/R) that gives a transient response.
function transient_neighbourhood()
    rows = Vector{Float64}[]
    for R in (0.5, 0.1), τm in (9.5, 10.0, 10.5), a in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0),
        b in (0.0, 5.0, 10.0, 15.0, 20.0, 30.0), Vr in (-65.0, -62.0, -60.0, -58.0, -55.0, -50.0)

        amplitudes = range(30, 140, step = 1.0) .* (0.5 / R)
        found = Float64[]
        nspikes = Int[]
        for I in amplitudes
            sp = transient_spikes((τm = τm, a = a, τw = 100.0, b = b, Vr = Vr), I, R)
            if is_transient(sp; ton = TON, dur = STEP_TRANSIENT)
                push!(found, I)
                push!(nspikes, length(sp))
            end
        end
        isempty(found) && continue
        push!(rows, [R, τm, a, b, Vr, first(found), last(found), length(found), minimum(nspikes), maximum(nspikes)])
    end
    header = ["R_GOhm", "tau_m", "a_nS", "b_pA", "u_r_mV", "I_low_pA", "I_high_pA", "n_amplitudes", "n_spikes_min", "n_spikes_max"]
    return header, reduce(hcat, rows)'
end

# Window of transient amplitudes of the book row for several integrators (dt-robustness).
function transient_robustness(p; R = 0.5)
    for (T, dt) in ((Float32, 0.125), (Float32, 0.025), (Float64, 0.125), (Float64, 0.005))
        found = [I for I in 40:0.25:80 if is_transient(
            adex_spikes(T; p..., R, I, ton = TON, toff = TON + STEP_TRANSIENT, dur = TON + STEP_TRANSIENT + 100, dt);
            ton = TON, dur = STEP_TRANSIENT)]
        println("  transient window of ", p, ", ", T, ", dt = ", dt, ": ",
                isempty(found) ? "none" : "$(first(found)) to $(last(found)) pA")
    end
end

# ── 2. Irregular pattern ────────────────────────────────────────────────────

const STEP_IRREGULAR = 3000.0     # ms

irregular_spikes(p, I; T = Float32, dt = 0.125, dur = STEP_IRREGULAR) =
    adex_spikes(T; p..., R = 0.5, I, ton = TON, toff = TON + dur, dur = TON + dur + 100.0, dt)

# Grid around the Table 6.1 row, a 3 s step: ISI statistics of every point.
function irregular_grid_scan()
    rows = Vector{Float64}[]
    for τm in range(9.5, 10.5, length = 5), a in range(-0.6, -0.4, length = 5), b in range(6.0, 8.0, length = 5),
        Vr in range(-48.0, -44.0, length = 5), I in 50.0:5.0:80.0

        s = isi_stats(irregular_spikes((τm = τm, a = a, τw = 100.0, b = b, Vr = Vr), I); ton = TON)
        push!(rows, [τm, a, b, Vr, I, s.n, s.cv, s.ndist, s.acmax, is_irregular(s)])
    end
    header = ["tau_m", "a_nS", "b_pA", "u_r_mV", "I_pA", "n_spikes", "cv", "n_distinct_isi", "acf_max", "irregular"]
    return header, reduce(hcat, rows)'
end

# Fine scan of u_r with the other values of the Table 6.1 row (tau_m = 9.9 ms, 65 pA).
function irregular_ur_scan()
    base = (τm = 9.9, a = -0.5, τw = 100.0, b = 7.0)
    rows = Vector{Float64}[]
    for Vr in -48.0:0.25:-44.0
        s = isi_stats(irregular_spikes((; base..., Vr), 65.0); ton = TON)
        push!(rows, [Vr, s.n, s.cv, s.ndist, s.acmax, is_irregular(s)])
    end
    return ["u_r_mV", "n_spikes", "cv", "n_distinct_isi", "acf_max", "irregular"], reduce(hcat, rows)'
end

# Candidate checked with other integrators over a 20 s step, and for sensitivity to the initial
# condition: a change of 1e-9 mV in v(0) must grow to a different spike train (chaos).
function irregular_robustness(p, I)
    for (T, dt) in ((Float32, 0.125), (Float32, 0.05), (Float32, 0.025), (Float64, 0.125), (Float64, 0.025), (Float64, 0.005))
        s = isi_stats(irregular_spikes(p, I; T, dt, dur = 20000.0); ton = TON, dt, maxlag = 60)
        println("  ", p, ", ", T, ", dt = ", dt, ": ", s.n, " spikes, CV ", round(s.cv, digits = 2),
                ", distinct ISIs ", s.ndist, ", max autocorrelation ", round(s.acmax, digits = 2),
                is_irregular(s) ? ", irregular" : ", not irregular")
    end
    a = adex_spikes(Float64; p..., R = 0.5, I, ton = TON, toff = TON + 20000, dur = 20100.0, dt = 0.025)
    b = adex_spikes(Float64; p..., R = 0.5, I, ton = TON, toff = TON + 20000, dur = 20100.0, dt = 0.025, v0 = -70.0 + 1e-9)
    for k in (10, 50, 100, 200)
        println("  spike ", k, ": difference between the two initial conditions ", round(abs(a[k] - b[k]), digits = 3), " ms")
    end
end

# ── 3. Phase diagram (Fig. 6.6) ─────────────────────────────────────────────

# Classes of the diagram; the code of a point is its index minus one.
const CLASS_NAMES = ["no spike", "tonic", "adapting", "initial burst", "bursting", "irregular", "other"]
const CLASS_COLORS = [:gray90, :royalblue, :seagreen, :darkorange, :firebrick, :purple, :white]

# Smallest step amplitude (pA) that gives a spike within `dur` ms, by bisection.
function rheobase(p, R; dur = 2000.0, dt = 0.05, lo = 0.0, hi = 2000.0, tol = 0.01)
    fires(I) = !isempty(adex_spikes(Float64; p..., R, I, dur, dt))
    while hi - lo > tol
        mid = (lo + hi) / 2
        fires(mid) ? (hi = mid) : (lo = mid)
    end
    return hi
end

# Class of a spike train under a step that starts at 0, from its ISIs. `settle` ms are discarded
# before the "tail" in which the steady pattern is read.
function classify(spikes; settle = 1000.0)
    isempty(spikes) && return 0
    length(spikes) < 5 && return 6
    isi = diff(spikes)
    tail = isi[spikes[2:end] .> settle]
    length(tail) < 6 && return 6
    # a reset above the exponential threshold makes the neuron fire again within a fraction of a ms
    # (runaway): not a pattern of the book
    minimum(tail) < 0.5 && return 6

    # smallest period p (in ISIs) with which the tail repeats within 5 %
    period = 0
    for p in 1:15
        length(tail) < 3p && break
        if all(abs(tail[k] - tail[k - p]) <= 0.05 * tail[k - p] for k in (p + 1):length(tail))
            period = p
            break
        end
    end

    if period == 1                                  # regular tail: tonic, adapting or initial burst
        steady = tail[end]
        all(abs.(isi[2:end] .- steady) .<= 0.05 * steady) && return 1   # tonic: constant after the first ISI
        isi[1] < 0.25 * steady && return 3                              # initial burst: first ISIs much shorter
        isi[1] < 0.95 * steady && return 2                              # adapting: ISIs lengthen, then settle
        return 6
    elseif period > 1                               # repeating group of ISIs: bursting if short and long ISIs alternate
        cycle = tail[(end - period + 1):end]
        return maximum(cycle) / minimum(cycle) > 3 ? 4 : 6
    else                                            # no cycle of up to 15 ISIs: irregular if it varies and is not correlated
        centred = tail .- mean(tail)
        denom = sum(abs2, centred)
        acmax = maximum(sum(centred[1:(end - l)] .* centred[(1 + l):end]) / denom for l in 1:min(30, length(tail) - 3))
        return (std(tail) / mean(tail) > 0.3 && acmax < 0.8) ? 5 : 6
    end
end

# Class map of one panel: rows are b (pA), columns u_r (mV), step of twice the rheobase, Float64, dt = 0.05 ms.
function parameter_space(; τw, τm, R, a = 0.001, Vrs = -60.0:0.25:-40.0, bs = 0.0:1.0:100.0, dur = 3000.0, dt = 0.05)
    I = 2 * rheobase((τm = τm, a = a, τw = τw, b = 0.0, Vr = -50.0), R)
    classes = zeros(Float64, length(bs), length(Vrs))
    for (i, b) in enumerate(bs), (j, Vr) in enumerate(Vrs)
        classes[i, j] = classify(adex_spikes(Float64; τm, a, τw, b, Vr, R, I, dur, dt))
    end
    return I, classes
end

# One cached panel: the first row of the file stores the step amplitude, the others the class map.
function cached_panel(name; kwargs...)
    _, data = cached_table(name, () -> begin
        I, classes = parameter_space(; kwargs...)
        header = ["u_r=" * string(v) for v in get(kwargs, :Vrs, -60.0:0.25:-40.0)]
        return header, vcat(fill(I, 1, length(header)), classes)
    end)
    return data[1, 1], data[2:end, :]
end

# ── Figures ─────────────────────────────────────────────────────────────────

function plot_parameter_space(panels, Vrs, bs; file)
    fig = Figure(size = (1100, 480))
    for (k, (title, (I, classes))) in enumerate(panels)
        ax = Axis(fig[1, k], title = title, xlabel = "u_r (mV)", ylabel = "b (pA)")
        heatmap!(ax, collect(Vrs), collect(bs), permutedims(classes), colormap = Makie.cgrad(CLASS_COLORS, categorical = true), colorrange = (-0.5, 6.5))
        text!(ax, 0.02, 0.97, text = "I = $(round(I, digits = 1)) pA", space = :relative, align = (:left, :top))
    end
    elements = [PolyElement(color = c, strokecolor = :black, strokewidth = 0.5) for c in CLASS_COLORS]
    Legend(fig[1, 3], elements, CLASS_NAMES)
    save(file, fig)
end

function plot_patterns(; file)
    cases = (
        ("Transient, Table 6.1 row, 54 pA", (τm = 10.0, a = 1.0, τw = 100.0, b = 10.0, Vr = -60.0), 54.0, 600.0),
        ("Transient, a = 1.7 nS, 65 pA", (τm = 10.0, a = 1.7, τw = 100.0, b = 10.0, Vr = -60.0), 65.0, 600.0),
        ("Irregular, u_r = -47.5 mV, 65 pA", (τm = 9.9, a = -0.5, τw = 100.0, b = 7.0, Vr = -47.5), 65.0, 3100.0),
    )
    fig = Figure(size = (1000, 800))
    for (k, (title, p, I, duration)) in enumerate(cases)
        _, E = library_run(; p..., I, t_off = duration - 80.0, duration, record = true)
        ax = Axis(fig[(k - 1) ÷ 2 + 1, (k - 1) % 2 + 1], title = title, ylabel = "V (mV)", xlabel = "Time (s)")
        # the irregular run lasts 3 s: show 1 s of it (interval in ms)
        SNN.vecplot!(ax, E, :v, add_spikes = true, color = :black, interval = k == 3 ? (500.0:1500.0) : nothing)
    end

    # ISI sequence of the irregular candidate and of the Table 6.1 row (periodic bursts)
    ax = Axis(fig[2, 2], title = "Interspike intervals", xlabel = "ISI index", ylabel = "ISI (ms)", yscale = log10)
    for (label, Vr, color) in (("u_r = -47.5 mV", -47.5, :purple), ("u_r = -46 mV (Table 6.1)", -46.0, :gray50))
        isi = diff(library_run(; τm = 9.9, a = -0.5, τw = 100.0, b = 7.0, Vr, I = 65.0, t_off = 3020.0, duration = 3100.0))
        scatterlines!(ax, 1:min(length(isi), 100), isi[1:min(end, 100)], color = color, markersize = 5, label = label)
    end
    axislegend(ax, position = :rb)
    save(file, fig)
end

# ── Main ────────────────────────────────────────────────────────────────────

function main()
    check_replica()

    println("\nTransient, amplitude scan of the Table 6.1 row")
    _, scan = cached_table("transient_amplitude_scan", transient_amplitude_scan)
    for R in (0.5, 0.1)
        sel = scan[scan[:, 1] .== R, :]
        hits = sel[sel[:, 6] .== 1, 2]
        println("  R = ", R * 1000, " MOhm: transient at ", isempty(hits) ? "no amplitude of the grid" : "$(hits) pA")
    end
    transient_robustness((τm = 10.0, a = 1.0, τw = 100.0, b = 10.0, Vr = -60.0))
    _, hood = cached_table("transient_neighbourhood", transient_neighbourhood)
    println("  ", size(hood, 1), " parameter sets of the neighbourhood have a transient window")

    println("\nIrregular, grid around the Table 6.1 row and scan of u_r")
    _, grid = cached_table("irregular_grid_scan", irregular_grid_scan)
    println("  ", count(grid[:, end] .== 1), " of ", size(grid, 1), " grid points are irregular")
    _, ur = cached_table("irregular_ur_scan", irregular_ur_scan)
    println("  u_r (mV) irregular with the other values of the row: ", ur[ur[:, end] .== 1, 1])
    irregular_robustness((τm = 9.9, a = -0.5, τw = 100.0, b = 7.0, Vr = -47.5), 65.0)

    println("\nPhase diagram")
    Vrs, bs = -60.0:0.25:-40.0, 0.0:1.0:100.0
    panelA = cached_panel("phase_tau_w_100ms"; τw = 100.0, τm = 10.0, R = 0.1, Vrs, bs)
    panelB = cached_panel("phase_tau_w_5ms"; τw = 5.0, τm = 10.0, R = 0.1, Vrs, bs)
    for (name, (I, classes)) in (("tau_w = 100 ms", panelA), ("tau_w = 5 ms", panelB))
        println("  ", name, ", step ", round(I, digits = 2), " pA: ",
                join(["$(CLASS_NAMES[c + 1]) $(count(==(c), classes))" for c in 0:6], ", "))
    end

    mkpath(OUT_DIR)
    plot_parameter_space(["τw = 100 ms" => panelA, "τw = 5 ms" => panelB], Vrs, bs; file = joinpath(OUT_DIR, "adex_parameter_space.png"))
    plot_patterns(; file = joinpath(OUT_DIR, "adex_irregular_transient.png"))
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    main()
end
