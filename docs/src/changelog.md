# Changelog

All history of the library, newest release first. The rest of the documentation describes the current
state only. Under each release, *Fixed* lists the changes that alter simulation or analysis results, *Improved* all other
changes (*Changed* lists breaking type or signature changes). Complete per-package changelogs: `CHANGELOG.md` of SNNModels, SNNUtils, SNNPlots and CalciumSpike, and
[`CHANGELOG_2.0.0.md`](https://github.com/JuliaSNN/SNNModels.jl/blob/main/CHANGELOG_2.0.0.md) of SNNModels (every 2.0.0 change with its migration).

## Unreleased

Compat stays `SNNModels = "2.6"`. SNNModels 2.6.3 is the current patch release; SNNUtils 1.2.0 and SNNPlots 1.1.0 go with it.

### SNNModels 2.6.3 (2026-12-22)

Correctness release: the simulation time and the step counter are exact for any run length. Results change for runs with a `dt` that is not a power of two, for runs longer than 2097 s, for models that reset their clock and for models with `AggregateScaling`.
Complete list with the size of each error: [`CHANGELOG.md`](https://github.com/JuliaSNN/SNNModels.jl/blob/main/CHANGELOG.md) of SNNModels.

#### Fixed

- **The clock is computed from the integer step counter, in `Float64`.** It was a `Float32` sum of `dt`: at `dt = 0.1ms` it was off by 0.1 ms after 1 s and 12 s after 10 min, and at every `dt` it stopped at 2097 s. Event-driven short-term plasticity, `SpikeTimeStimulus`,
  `PoissonInterval`, `PoissonVariable`, the recorded spike times and the time axes of the records read it. At `dt = 0.125ms` below 2097 s the results are bit-identical.
- **Periodic operations act at the right steps.** Above 2^24 steps (28 min at 0.1 ms) the `Float32` step counter merged neighbouring steps: normalisation, `AggregateScaling`, turnover and sampled records acted several times in a row or not at all.
- **A reset of the clock does not change the past.** After `reset_time!(model)` stored spike times, records and short-term plasticity state are shifted to times at or below 0. The first spikes after a reset no longer get a wrong short-term plasticity recovery, and a `SpikeTimeStimulus` is no longer silent after a reset.
- `AggregateScaling` keeps slow changes of its target weight (`WT` is `Float64`), `train!` with a `Float64` duration runs the same number of steps as `sim!`, and the sampling period of legacy records follows the `dt` of the run.

#### Changed

- **Spike times are `Float64`.** `Spiketimes` is `Vector{Vector{Float64}}`, as are the results of `spiketimes`, `isi`, `spikes_in_interval` and the other spike-train functions. `get_time` and the time given to `perturbation!` and to the rate function of `PoissonVariable` are `Float64`; `get_step` is an `Int`.
- Who is affected and what to change: a function restricted to `Vector{Vector{Float32}}` takes `Spiketimes` instead, or is called with `spiketimes(Float32, p)`; a function restricted to `t::Float32` accepts `Float64`; a threshold compared with `t` is written in `Float64` (`0.3`, not `0.3f0`);
  `eltype(model.time.t)` no longer gives the precision of the model, use `float_type(model.time)`. To skip or mute the spikes of a `SpikeTimeStimulus`, set `stim.next_index[1]` (`-1` mutes) after `reset_time!(model)`; writing `next_spike` has no effect.
- Files are written in layout 3: SNNModels 2.5.0 to 2.6.2 refuse them. Files of earlier versions load.
- No option reproduces the old results.

### SNNUtils 1.2.0

Requires SNNModels 2.6.3.

#### Fixed

- **Sequence and SpikeTimit times are `Float64`.** `sign_intervals`, `generate_sequence`, `to_sequence` and `sequence_end` added durations in `Float32`: with 62.3 ms phonemes the stimulus windows were wrong by more than half a step from 23 s on. `spiketime_parameter`, `ms_intervals` and `label_intervals`
  rounded to `Float32`, which moved half of the spike times by more than half a step at 2100 s.
- `score_spikes` bins the exact spike times of the population.

#### Changed

- `sign_intervals`, `all_intervals`, `ms_intervals`, `label_intervals`, the time rows of sequences and `to_snn_spiketimes` return `Float64`. Code that needs `Float32` converts explicitly.

### SNNPlots 1.1.0

#### Improved

- `raster` and `raster!` accept spike trains of `Float32` or `Float64` and plot the times in `Float64`.
- The time axis of `vecplot` is in ms, as in `raster`: the x label reads "Time (ms)".

## 2.2.1 (SpikingNeuralNetworks 2.2.1, 2026-12-22; SNNModels 2.6.2)

Documentation release and deployment fix. No change of code or results. Compat stays `SNNModels = "2.6"`; SNNModels 2.6.2 is the current patch release.

### SpikingNeuralNetworks 2.2.1

#### Improved

- **The "stable" documentation follows the releases.** `TagBot` created the release tags with `GITHUB_TOKEN`, and tags created that way do not start
  the `Documentation` workflow, so the site held only `v1.0.0` and `dev` and "stable" pointed to `v1.0`. `TagBot` now authenticates with the deploy key
  (`ssh: ${{ secrets.DOCUMENTER_KEY }}`), and the `Documentation` workflow has `workflow_dispatch`, so the documentation of a tag can be built by hand.
- **The threads page is rewritten**: a third of its length, the runnable example first, and the behaviour of SNNModels 2.6.2 (automatic choice of the settings, with `train = true` for plastic
  networks; when threads do not help; measured times).
- **Shorter guide pages** on plasticity and populations: the update order, amplitude signs and clamping of the pair STDP rules are on the plasticity conventions page, the `IF` equation on the
  integrate-and-fire page.

### SNNModels 2.6.2 (2026-12-22)

Patch release: performance fix for plastic synapses with `neurons_per_thread > 0`. No change of results: bit-identical for every setting and thread count.

#### Improved

- **One threading decision per plastic synapse.** The delivery, the weight passes of the STDP rules and the short-term plasticity of a synapse with a rule used to count different operations against
  `SYN_MIN_OPS` (the delayed delivery added `Npost / 4` for its arrival pass, the weight passes did not), so at thresholds of 2000 to 3000 the delivery ran threaded and the weight passes serial, and the weights
  written by one core were read by the others. Now `prepare_spikes!` decides once per step and synapse, from the running mean (window of 32 steps) of the operations of the synapse, and every kernel reads the
  decision. The decision switches to threaded at 1.25 times `SYN_MIN_OPS[]` and back below 0.75 times, so it does not flip when the activity fluctuates around the threshold; it depends on the spikes only, never on time.
  `SYN_MIN_OPS[] = 0` threads every plastic synapse and `typemax(Int)` none. A synapse without plasticity keeps the rule of the operations of the step. The weight passes of vSTDP, vSTDPDense and `iSTDPPotential` are
  serial: only the delivery counts for the decision of their synapse. Against 2.6.1 with `neurons_per_thread = 512` (4 / 8 threads): AdEx with STDP, 10 000 neurons, 14 % / 9 % faster, with normalisation
  13 % / 8 %; no network of the comparison (33 cases) is slower. The default threshold stays 3000.
- The state of the decision is kept in `ChunkPtr` (not part of the saved state: `upgrade_typemap` reads a stored `ChunkPtr` as an empty one, so files of 2.5.0 and 2.6.1 load, and files written by this version
  load in 2.6.1 with a JLD2 warning about the two dropped fields).

### SNNModels 2.6.1 (2026-12-22)

Patch release: faster threaded synapses, docstring and reference clean-up, new tests. No change of results. Version 2.6.0 was not registered: updating from 2.5.0 brings the changes of both releases.

#### Improved

- **Threaded synapses start at 3000 operations per step** (`SNNModels.SYN_MIN_OPS[]`, was 8000; spikes times fan-out). With the old value the spike delivery of most networks stayed on one core. Only runs with
  `neurons_per_thread > 0` are affected; results are bit-identical for any value. `SNNModels.SYN_MIN_OPS[] = 8000` restores the old threshold.
- **`set_optimal_neurons_per_thread!` also chooses the synapse threshold.** The keyword `syn_min_ops = [1000, 3000, 8000]` lists the candidates (a single value keeps the threshold fixed), timed jointly with
  the `neurons_per_thread` candidates; every returned row has the new field `syn_min_ops`. Candidates are timed interleaved after a warm-up (`warmup`, in steps), and threading off and the larger threshold are
  preferred unless another candidate is faster by more than 3 %. `train = true` times `train!` instead of `sim!`, which includes the plasticity kernels.
- The docstrings of `src/` describe the current behaviour only; the version-history and bug notes they carried are in the SNNModels changelog. New behavioural test of the AdEx firing patterns
  (`test/pop/adex_firing_patterns.jl`).

## 2.2.0 (SpikingNeuralNetworks 2.2.0, 2026-12-22; SNNModels 2.6.1)

Rename of the `Poisson` population to `PoissonPopulation`. Requires SNNModels 2.6.

### SNNModels 2.6.0

#### Changed

- **`Poisson` renamed `PoissonPopulation`.** The exported name `Poisson` clashed with `Distributions.Poisson` for every script that loaded
  both packages. `SNNModels.Poisson` remains as a deprecated binding (not exported) to the same type, with a warning at use. Old JLD2 files
  saved with `Poisson` load into `PoissonPopulation`. The parameter types (`PoissonParameter`, `PoissonHomoParameter`,
  `PoissonHetParameter`) are unchanged.

### SpikingNeuralNetworks 2.2.0

#### Breaking changes

- **`Poisson` is no longer exported.** Write `PoissonPopulation(...)` or `SNN.Poisson(...)` where a script used the bare name `Poisson(...)`.

#### Improved

- **`PoissonPopulation` is exported** (`SNN.PoissonPopulation`);
  `using SpikingNeuralNetworks, Distributions` has no name clash.
- **`SNN.Poisson` is kept as an alias** of the same type (`SNN.Poisson === SNN.PoissonPopulation`), silent and not exported: existing
  scripts that write `SNN.Poisson(...)` run unchanged.
- Compat `SNNModels = "2.6"`.

## SNNModels 2.5.0 and 2.4.0 (not yet in a SpikingNeuralNetworks release)

Taken from the SNNModels changelog.

### SNNModels 2.5.0 (2026-12-06)

Heterogeneous `GLIF` and alpha-synapse parameters, the double-alpha synapse and multi-receptor connections, for networks of many populations with several receptors per target; and coupled rate and spiking networks (`SigmoidRate`, `RateSpikeSynapse`, explicit weight matrices for the rate connections).

#### Improved

- **Heterogeneous `GLIF` parameters.** Every numeric field of `GLIFParameter` takes one of three forms: a scalar (compiled like 2.4.0,
  bit-identical results, the same step time within the noise), a vector with one entry per neuron, or `Indexed(table, index)` (one table
  row per parameter set, a `UInt8`/`UInt16` row map shared by the fields). The after-spike-current fields are tables with one column per
  current. New: `Cst`, `Indexed`, `compact_index`, `sample_rows`, `table_field`, `GLIFParameter(table_of_parameters, index)`,
  `refresh_coefficients!`. The per-step coefficients are computed once per table row (or neuron) and per `dt`; no allocation per step.
  Below 70 000 neurons an `Indexed` parameter is expanded per neuron for the coefficient stage, above it the stage reads the row table
  through the map (faster at large N, less memory).
- **`AlphaCurrentSynapse`: per-neuron or per-row time constants** (`τ` as a vector, a matrix `N x receptors` or an `Indexed` table), with
  the exact-mean coefficients computed once per row and receptor. The plain call `AlphaCurrentSynapse(τ = [...], names = ...)` is unchanged.
- **New synapse type `DoubleAlphaCurrentSynapse(; τ_fast, τ_slow, amp_slow, names, polarity)`**: ports of the `glif_psc_double_alpha` kind. One
  weight per port drives a fast and a slow alpha function (`amp_slow` times the weight); the three kinetics are per-port vectors, matrices
  `N x ports` or `Indexed` tables; exact-mean integration. Its port matrix `receptor_matrix(population)` (`n_ports x N`) is the buffer that
  connections write to; the buffers `:r1 .. :rn` are its rows.
- **Receptor polarity** (`AlphaCurrentSynapse` and `DoubleAlphaCurrentSynapse`: `polarity = [:exc, :inh, ...]`, `exc = ..., inh = ...` for the
  single-alpha one). A `SpikingSynapse` (also the multi-receptor form, per receptor) warns on weights of the opposite sign;
  `monitor!(E, [:syn_curr_exc, :syn_curr_inh])` records the two parts of `syn_curr`.
- **Multi-receptor `SpikingSynapse`**: one connection object per (presynaptic, postsynaptic) population pair that carries every receptor of the target, with a receptor
  index and a delay per synapse (`SpikingSynapse(pre, post; i, j, w, receptor, delaytime)`, or `receptor = ...` with a sparse `conn`). Repeated (post, pre) pairs stay separate synapses.
  Delays are queued by arrival step, so a step costs the synapses emitted and arriving and no pass over the receptor matrix; the sums equal those of one single-receptor object per receptor,
  bit for bit, also threaded. For 4371 neurons, 10 receptors, 53 delays and 4 Hz firing, one thread: 12 us per step for 1e6 synapses against 61 us for ten single-receptor objects; 361
  pair objects of 20k synapses cost 0.44 ms per step against 5.3 ms for 3610 objects (`validation/multi_receptor` of the JuliaSNN publication; indicative, the machine was loaded).
  No plasticity on these objects (an `ArgumentError`). Works on `AlphaCurrentSynapse` (receptor `k` is row `k`) and on `DoubleAlphaCurrentSynapse` (receptor `k` is port `k`).
- **`receptor_matrix(post)`**: the receptor buffers of `AlphaCurrentSynapse` and the ports of `DoubleAlphaCurrentSynapse` are the rows of one `n x N` matrix (the buffers `:r1 .. :rn` are views of its rows).
  `SpikingSynapse`, `PoissonStimulus`, `SpikeTimeStimulus` and `PoissonStimulusLayer` type their target variable separately from the weights, so they accept such a row.
- **Saved files.** Models written by 2.4.0 with GLIF populations load with the current types (`upgrade_typemap`, JLD2 function type map)
  and continue bit for bit (also the connections and stimuli of such files, which gained the type parameter `GT`); `SNNsave` writes a format entry and `SNNload` refuses a newer format with a readable error.

- **`SigmoidRate`** (with `SigmoidRateParameter`): rate units `τ dx/dt = -x + g + I`, `r = rmax / (1 + exp(-β (x - θ)))`, with `r` in kHz
  (library units), forward Euler, Float32 and Float64, deterministic initial state `x = 0`. Defaults `τ = 10ms`, `rmax = 100Hz`, `β = 1`,
  `θ = 4`. The logistic is computed as `(rmax/2)(1 + tanh(β (x - θ)/2))` so that the Float32 loop vectorises; exactly `rmax/2` at `θ`, exactly
  0 far below it. A spike of weight `W` delivered by `SpikeRateSynapse` makes `x` jump by `W/τ`; an excitatory-inhibitory Wilson-Cowan model is
  two `SigmoidRate` populations coupled by `RateSynapse` (voltage form, without the refractory factor). Invalid parameters (`τ`, `rmax`, `β`
  not positive, or any not finite) raise an `ArgumentError` (`test/pop/sigmoid_rate.jl`, Float64 entry in `test/pop/precision_populations.jl`).
- **`RateSpikeSynapse`** (exported): from a `SigmoidRate` population to any synaptic target of a spiking population (`IF` receptors, dendrites
  of `Tripod`/`Multipod`/`BallAndStick`, `Identity`), `g_i += dt Σ_j W_ij r_j`: the expected input of Poisson trains of rates `r_j` with
  per-spike weights `W_ij` (the weight of a `SpikingSynapse`). Deterministic: the target gets the mean of the Poisson input, not its
  fluctuations. Mean conductance of an `IF` target: `W r τe` in continuous time, `W r (τe - dt)` with `SingleExpSynapse` and `W r τre τde`
  with `DoubleExpSynapse` (forward Euler; tested in `test/syn/rate_connections.jl`). `conn` is a matrix or the `SpikingSynapse` connectivity
  `NamedTuple`; another presynaptic population raises an `ArgumentError`. A two-way coupled network is tested in `test/network/multiscale.jl`.
- `RateSynapse` and `SpikeRateSynapse` accept an explicit weight matrix `conn` (size `N_post x N_pre`; with `μ` or `p` an `ArgumentError`, of
  another size a `DimensionMismatch`). The random weights (`μ`, `p`) are drawn with the same calls as before.
- `SpikeRateSynapse` is exported (`SNNModels.SpikeRateSynapse` still works).
- The `WilsonCowan` docstring points to `SigmoidRate` for the excitatory-inhibitory Wilson-Cowan model (`WilsonCowan` itself is unchanged).
- The history notes in the docstrings of `RateSynapse` and `SpikeRateSynapse` (behaviour up to 1.8.4, a former Brian2 link) were removed; that
  history is in this changelog.

#### Changed

- `GLIFParameter` has one type parameter per field (`GLIFParameter{FT,...}`); the keyword `VFT` of its constructor is dropped
  (`GLIFParameter(; FT = Float32)` sets the precision). Code that names the old type parameters needs the new ones; `@update` on a
  Float64 `GLIFParameter` rebuilds with the default `FT`, as before.
- `AlphaCurrentSynapse`, `AlphaCurrentSynapseVars` and `GLIF` have more type parameters and fields; `SpikingSynapse` and the three stimuli have the type parameter `GT` (target variable).

#### Fixed

- `RateSynapse` and `SpikeRateSynapse` onto a Float64 population wrote into a Float32 copy of its input `g`: the coupling was missing, without
  an error. `SpikeRateSynapse` raised a `MethodError` with a Float64 step. Both now take the precision of their target (weights, parameter,
  aliased `g` and rates) and refuse mixed precisions with an `ArgumentError` naming both types. Results change only for Float64 rate networks
  (which had no coupling). Float32 rate models are bit-identical: weights of the random path against a copy of the old formula
  (`test/syn/rate_connections.jl`, T10), the `Rate`/`WilsonCowan` loops against copies of the old loops (`test/pop/ml_rate_update_loop.jl`),
  and SHA-1 digests of the state, weights and records of a `Rate`/`WilsonCowan`/`RateSynapse`/`SpikeRateSynapse` network after construction,
  200 ms of `sim!` and 50 ms of `train!` are identical between 2.3.1 and this version.

### SNNModels 2.4.0

New model `GLIF` (the generalized leaky integrate-and-fire neurons of Teeter et al. 2018, the point models of the Allen Cell Types
Database, levels 1 to 5) and the synapse `AlphaCurrentSynapse`. Additive: existing models are unchanged (results identical).

#### Improved

- **`GLIF`** with **`GLIFParameter`**: LIF, LIF-R, LIF-ASC, LIF-R-ASC and LIF-R-ASC-A, selected by the three mechanism flags of NEST
  `glif_psc` (`GLIFParameter(level)` sets them; other combinations are an error, as in NEST). The model is linear between spikes and is
  integrated exactly for an input held at its step mean: exponential step of the membrane, exact means of the after-spike currents and of
  the synaptic current over the step, exact spike and voltage threshold components (the voltage component follows the membrane whatever
  drives it, the synaptic current included). Reset from the voltage that crossed the threshold; refractory period with the state frozen and
  the decays over `t_ref` applied at the spike. Float32 and Float64, threaded chunks, no allocation. Spike times agree with NEST
  `glif_psc` (dt 0.1 ms) and with the Allen SDK as both step sizes shrink (`validation/glif` of the JuliaSNN publication).
  Cost per neuron and step (one thread, N = 10 000, Float32): 1.4 ns for level 1 and 2.0 ns for level 5 with one receptor, 6.2 ns for
  level 5 with the four BMTK receptors; IF with `CurrentSynapse` 1.0 ns (`bench/glif_bench.jl`).
- **`glif_parameter_from_allen`**, **`glif_parameter_from_nest`**, **`glif_synapse_from_nest`**: `GLIFParameter` from an Allen
  `neuron_config` dictionary (SI units, `coeffs` applied, the BMTK mapping) or from a NEST / BMTK `glif_psc` dictionary, and the
  receptors of its `tau_syn`. Dictionary input (no JSON dependency).
- **`AlphaCurrentSynapse`**: any number of current-based alpha-function receptors (`:r1 .. :rn` or names), selected by the connection
  (NEST `receptor_type` k is `:rk`), signed weights in pA, weight `w` peaks at `w` at `t = τ` (the NEST normalisation). Exact propagation
  and exact step-mean current. Works with every generalized IF population.

## 2.1.0 (SpikingNeuralNetworks 2.1.0; SNNModels 2.1.0 to 2.3.0; SNNUtils 1.1.0; CalciumSpike 1.1.0)

### Fixed

- **Receptor kinetics (SNNModels 2.2.0).** `ReceptorSynapse` and `MultiReceptorSynapse` (soma and dendrites of `Tripod` and
  `BallAndStick`, point neurons with receptors) peak at `g0` at any `dt`. Before, the peak was `c(dt) g0` with
  `c = α dt / (1 - exp(-α dt))`, `α = 1/τr - 1/τd` (AMPA and GABAa 17 to 23 % too high at `dt` 0.1 to 0.125 ms, NMDA 5 to 6 %, GABAb
  below 0.2 %). To reproduce an old run: `g0_new = c(dt) g0_old`, per receptor, at the `dt` of the old run. `exact = false`
  keeps the old discrete update (used by `TripodPaper`).
- **Tripod and BallAndStick soma clamp (SNNModels 2.1.0).** During the back-propagating spike (`up`) and the refractory period
  (`τabs`) the dendrites only relaxed axially towards the clamped soma, without leak or synaptic current (NMDA included), so one
  somatic spike could end an NMDA plateau. They now integrate the full dendritic equation with the Heun scheme (plateau of paper
  Fig. 8 protocol 28.7 ms to 54.2 ms; network rate +1.5 to +2 % for `Tripod`, below 0.3 % for `BallAndStick`).
- **GABA and AMPA defaults of `Tripod` and `BallAndStick` (SNNModels 2.1.0).** Somatic and dendritic GABAa `E_rev` -70 to -75 mV,
  somatic GABAa `τr` 0.1 to 0.3 ms, somatic AMPA `τr` 0.26 to 0.25 ms (values of the published Tripod code).
- **`PostSpike` defaults (SNNModels 2.1.0).** `τabs` 1 to 2 ms, `τA` 10 to 30 ms, `AP_membrane` 10 to 20 mV, and `Vspike` of `Tripod`
  and `BallAndStick` -10 to 0 mV. The refractory period of `IF` and `AdEx` doubles (default `IF` benchmark: 315 to 238 Hz).
- **Length presets (SNNModels 2.1.0).** `proximal_distal` and `proximal_proximal` are the fixed lengths (150/400 um, 150/150 um) of the
  paper; the random ranges are `random_proximal_distal` and `random_proximal_proximal`.
- **`IZ` (SNNModels 2.2.0).** Default `ge`, `gi` start at zero; they were random with means 40 and 200 and every default `IZ` diverged.
- **`HH` (SNNModels 2.2.0).** The 0/0 point of the rate functions (`v` exactly -50, -23 or -48 mV) gives its limit instead of `NaN`.
- **`score_spikes` (SNNUtils 1.0.1).** The counting window follows `window` and `delay`; outputs differ from earlier ones only for
  `delay > 10 ms`, `delay = nothing`, or windows ending past `offset_times[end] + 100`.

### Improved

- **Multipod (SNNModels 2.3.0).** New `Multipod` (soma with 1 to 64 passive dendrites), `MultipodParameter`, `MultipodPaper`,
  `declare_multipod`, `set_dendrite_length!`, `ndendrites`; equal to `Tripod` for two dendrites, bit for bit. Re-exported as `SNN.<name>`.
- **vSTDP delay and triplet option (SNNModels 2.3.0).** `delay_uv` of `vSTDPParameter` and `vSTDPDenseParameter`; `nearest` of
  `STDPTriplet`. Voltage rules on a `Tripod`, `Multipod` or `BallAndStick` compartment read that compartment.
- **TripodPaper (SNNModels 2.1.0).** `TripodPaper`, `PaperScheme` (the integration scheme of the published code, field `scheme` of
  `Tripod`), `HeunScheme`, mouse synapses (`DuarteGluDend`, `TripodDendSynapseMouse`, `MouseNMDA`), `NMDAVoltageDependency(approx)`,
  `ReceptorSynapse(decay)`, dendrite diameter `d`, `El_dend`, 1000 um length guard. Re-exported as `SNN.<name>`.
- **Synapses and API (SNNModels 2.2.0).** Field `exact` of `ReceptorSynapse`; `SynapseNormalization` about 7 times faster; `firing_rate` of
  a silent population returns zeros; positional `AggregateScalingParameter` accepts `Wmax`; `record` on an empty record and `monitor!` on a
  key already monitored give explicit messages; dendrite lengths of any `Real` type; thread-safe receptor registry.
- **SNNUtils 1.1.0.** Submodule `SNNUtils.SpikeTimit` (Spike TIMIT reader, migrated from SpikeTimit.jl; remove that package from the
  environment). `create_dataset` stores `Transcription` objects, `select_words` samples without replacement by default,
  `get_ordered_spikes` takes seconds.
- **CalciumSpike 1.1.0.** `seed` keyword of `calcium_trace`, `generate_synthetic_data`, `biophysical_calcium`; compat `SNNModels = "1.7.2, 2"`.
- Compat `SNNModels = "2.3"`.

## 2.0.1 (SpikingNeuralNetworks 2.0.1; SNNModels 2.0.1 to 2.0.3; SNNUtils 1.0.1)

### Fixed

- **`STTC` (SNNModels 2.0.1).** Both trains are restricted to the interval and the total time is the union of the windows (Cutts and Eglen 2014); 2.0.0
  returned values above 1 in absolute value and `NaN`.
- **Perturbation windows (SNNModels 2.0.2).** Window numbers are never reused; after deleting window 2 of `{1, 2, 3}` the next flush overwrote window 3.

### Improved

- **Perturbation records (SNNModels 2.0.2).** One `PerturbationStore` / `PerturbationSpikeStore` per (object, variable, condition); `perturbation_windows`,
  `compact_perturbation_records!` (one-time conversion of older files). Output of `perturbation_record` unchanged.
- **`:fire` records (SNNModels 2.0.3).** Neuron ids stored as `Int32`; `monitor_time` sizes the `:fire` buffer; `get_git_commit_hash(; dir)` and provenance of
  `write_config` from outside the repository.
- **`monitor_rate` (SNNModels 2.0.1)** carries units (`50Hz`); a plain number is an `ArgumentError`.
- Performance comparison page.

## 2.0.0 (SNNModels 2.0.0, SpikingNeuralNetworks 2.0.0, SNNUtils 1.0.0, SNNPlots 1.0.0, CalciumSpike 1.0.0)

### Fixed

- **Random streams.** Poisson stimuli and populations draw one random number per spike: same laws, different streams, so seeded 1.9 runs are not reproduced.
- **Delays.** Delays are rounded up to whole steps (`ceil(delay / dt)`); at `dt` such as 0.1 ms, 1.9.1 delivered 22 to 80 % of the events one step late.
- **Plasticity.** STDP weights differ from 1.9.1 by `Float32` rounding (lazy traces); `vSTDPParameter` is event-driven (the 1.9.1 rule is `vSTDPDenseParameter`).
- **Tripod and BallAndStick** use `param.physiology`.

### Improved

- **Speed and memory.** E/I balanced network 8 to 12 times faster than 1.9.1; synapse memory 29 to 9 bytes per synapse; event-driven vSTDP, ring-buffer
  delays, one spike list per population, vectorised Tripod and BallAndStick, flush-to-zero of subnormals, no allocation per step.
- **New.** `Float64` by population type; `with_plasticity`, `without_plasticity`, `change_plasticity`; opt-in threading (`neurons_per_thread`).
- **Removed.** `iSTDPTime`; code that was not loaded (Multipod of 1.x, `IF_CANAHP`, `AdExMultiTimescale`, `VariableInputParameter`, stale SNNUtils parameter sets, SNNPlots Plots.jl backend).
- **Upgrading from 1.x.** Files saved with version 1 are refused at load: rebuild the model from its configuration. Read plasticity state with `plasticity_value`,
  `trace_values`, `sync_traces!`. Call `SNNModels.ensure_transpose!(syn)` before `syn.J` / `syn.index`; read `syn.ρ` with `SNNModels.efficacy`.
  `syn.param.delaytime` has length 1 when all delays are equal. For `Float64` build populations with `VFT = Vector{Float64}` and rules with `FT = Float64`.
  `flush_subnormals = false` restores IEEE behaviour. Positional constructors of the changed structs need the new fields. Do not write `pop.fire` of an
  integrate-and-fire population between its `integrate!` and the end of the step.

## 1.9.0 (SNNModels 1.9.0, SNNPlots 0.2.11, SNNUtils 0.2.10, SpikingNeuralNetworks 1.3.0)

### Fixed

- **Tripod and BallAndStick.** The somatic exponential term is `gL ΔT exp((V - θ)/ΔT)` (it lacked `gL`): rheobase -29 % (1134 to 814 pA), rate at 1500 pA 24 to 44 Hz,
  E rate of a 400-cell E/I network doubled. The Heun stages are consistent (spike times moved by up to 7 ms over 500 ms). Refractory counters keep at least one
  step per period. New: `Vspike` (default -10 mV then), dendritic `El` used, `Is`/`Id` of `BallAndStick` applied.
- **Tsodyks-Markram STP.** `MarkramSTPParameter*` follow Mongillo et al. (2008): the same `u^+` sets the efficacy `u^+ x` and the depletion of `x`; before, the efficacy used `u`
  before the jump (first spike from rest `U(2 - U)` instead of `U`; with `U = 0.3`, `τF = 500` ms, `τD = 70` ms a 20 Hz train facilitated before and depresses now).
- **Membrane parameters.** `C`, `gl`, `R`, `τm` of `AdExParameter` and `IFParameter` are consistent (`τm = C/gl`, `R = 1nS/gl`): construction takes a pair, one value alone is an
  `ArgumentError`, more than two must agree within 0.1 %; changing one value updates the others (`τm` keeps `gl`, `C` keeps `gl`, `gl` or `R` keeps `C`). `@update! cfg.adex.τm = x` on a
  `Tripod` had no effect and sets `C = τm gl` now; `AdExParameter(gl = 40nS, τm = 20ms)` gives `C = 800pF` (was 281 pF). New: `with_membrane`, `resolve_membrane`, `membrane_update`.
- `HH` and `MorrisLecar` flag one spike per action potential (about 60 at `dt = 0.01 ms`); `Rate` and `WilsonCowan` reset `g` every step; `Confavreux2025Synapse` increments by `w` (was `w dt`).
- `AggregateScaling` time constants in ms, rate units, correct summed weight; `HetRec` baseline with `dt`; `AdditiveNorm` restores the summed weight.
- vSTDP and `iSTDPPotential` voltage traces start at the membrane potential; time axis of `record` / `interpolated_record` exact; SNNPlots `stdp_test` / `stdp_kernel` measure one pair (the kernel included an extra causal pairing).
- SNNUtils `quaresima2022_nar` returns `Tripod` keyword arguments.

### Improved

- `BalancedStimulus`, FORCE and PINning connections, `train!` with `IZ`/`HH`/`MorrisLecar` or without connections, connections onto `MorrisLecar`/`ExtendedIF`/`WilsonCowan`, several analysis, IO and SNNUtils functions work;
  35 exported but undefined names were removed.

## Earlier 1.x releases

### Fixed

- **`iSTDPRate` (SNNModels 1.5.0 to 1.8.1).** Potentiation at a postsynaptic spike was applied to the wrong synapses; rerun simulations that used it.
- **`STDPGerstner` (before SNNModels 1.8.2).** Amplitudes were applied twice (effective `A^2`, sign lost); old amplitude `A` corresponds to `±A^2` now.

### Improved

- Notes of SpikingNeuralNetworks 1.2.1, SNNModels 1.8.2 to 1.8.4 and SNNPlots 0.2.10:
  [release notes of SpikingNeuralNetworks 1.3.0](https://github.com/JuliaSNN/SpikingNeuralNetworks.jl/blob/5a6dffb03664c6ac593e0bcb3777870597eead1b/docs/src/release_notes.md).
