# Threads and multicore

```@meta
CurrentModule = SNNModels
```

After this page you can switch threading on, let the library choose its settings, know which parts
of a step run in parallel, and decide between threads and several processes.

Threading is **off by default**. With one Julia thread, or with `neurons_per_thread = 0`, the serial
loops run and no worker thread is touched. Threading does not change results: they are bit-identical
for every setting and thread count.

**It often does not pay.** Networks of simple neurons below about 10 000 neurons, and models of many
small dense populations, run slower threaded than serial (see [Limits](#Limits)). Measure before you
use it in a production run.

## Switch it on

Start Julia with several threads (`julia -t 8`, `JULIA_NUM_THREADS=8` or `-t auto`), then let the
library time a copy of your model and keep the fastest settings:

```@example threads
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 2000)
drive = SNN.Stimulus(SNN.PoissonFixed(rate = 2kHz), E, :ge)
model = SNN.compose(; E, drive, silent = true)

SNN.set_optimal_neurons_per_thread!(model; verbose = false)   # use train = true for plastic networks
SNN.sim!(model, 100ms)
SNN.neurons_per_thread()                                      # the chunk size that was kept (0 = off)
```

`set_optimal_neurons_per_thread!` times the chunk sizes 128 to 2048 neurons and threading off,
jointly with the synapse thresholds 1000, 3000 and 8000 ([below](#What-runs-in-parallel)), and
keeps the fastest pair. Threading off and the larger threshold win unless another pair is faster by
more than 3 %. The model is not touched, and with one thread the call does nothing. Use `train = true`
for a plastic network, so that the plasticity kernels are timed too. Call it on the machine and with
the thread count of the production run: the optimum depends on both. A result of "off" means that
threading does not help this model.

To set the chunk size by hand:

```@example threads
SNN.sim!(model, 100ms; neurons_per_thread = 512)    # this run only (also train!)
SNN.set_neurons_per_thread!(512)                    # every following run
SNN.with_neurons_per_thread(1024) do                # a temporary setting
    SNN.sim!(model, 100ms)
end
SNN.set_neurons_per_thread!(0)                      # off
```

`0` and `Inf` mean off. The synapse threshold is `SNNModels.SYN_MIN_OPS[]`.

## What runs in parallel

| Part of the step | Threaded | Notes |
|---|---|---|
| Neuron update and synaptic-variable update of `IF`, `AdEx`, `Identity`, `BallAndStick`, `Tripod`, `Multipod` (and the `PaperScheme` variants) | yes | by chunk of neurons |
| Other populations (`IZ`, `HH`, `MorrisLecar`, rate models) | no | serial |
| `forward!` of `SpikingSynapse` | yes | by postsynaptic range; each target receives its additions in serial order |
| Event-driven `STDP` rules, `iSTDPRate` and short-term plasticity of `SpikingSynapse` | yes | same partition |
| `SynapseNormalization` (sums and update) | yes | sums by postsynaptic range, update by blocks of synapses |
| `vSTDP`, `iSTDPPotential`, `AggregateScaling` | no | their weight updates are serial; a synapse with such a rule threads its spike delivery only |
| Stimuli, recording, clock, spike lists | no | serial |

**Synapses start threading at `SYN_MIN_OPS[]` operations per step (default 3000).** An operation
is one synapse reached by a spike: spikes times fan-out. Below the threshold the fork costs more
than it saves and the synapse runs on the calling thread. `SynapseNormalization` applies the
threshold to its number of synapses.

A synapse with plasticity takes one decision per step for its delivery and its plasticity, so the
weights are not written by one core and read by another. The decision uses the mean of the
last 32 steps: it switches to threaded at 1.25 times `SYN_MIN_OPS[]` and back below 0.75 times, so it
does not flip when the activity fluctuates around the threshold. `SYN_MIN_OPS[] = 0` threads every
plastic synapse and `typemax(Int)` none. A synapse without plasticity compares the operations of
each step with the threshold.

The best threshold depends on the network. At 4 threads (`SNNModels.SYN_MIN_OPS[]` = 8000, 3000, 1000;
ms per simulated second, median):
`adex_stdp` N = 50 000 gives 1360, 986, 979; `lif` N = 50 000 gives 506, 496, 369; eight dense
populations of 6000 neurons give 1132, 1178, 1327 against 1026 serial
[measured, `partition_audit/min_ops_groups.txt`, SNNModels 2.6.1]. A plastic or large network gains
from 3000, a large network of simple neurons from 1000, and a small dense one from no threading.

## Limits

The serial parts bound the gain: the neuron update is only part of a step, and stimuli, recording
and spike lists stay serial. Every fork and join costs time and moves cache lines between cores.

Serial against 4 and 8 threads with `neurons_per_thread = 512`, ms per simulated second
[measured, `performance_test/reports/20261222-164138_gate_vs_2.6.1.md`, SNNModels 2.6.2 candidate, Xeon w5-3425, medians of 9 repeats]:

| Network | N | Serial | 4 threads | 8 threads | Speed-up, 4 / 8 |
|---|---|---|---|---|---|
| `AdEx` with STDP | 50 000 | 2574 | 962 | 701 | 2.7 / 3.7 |
| `AdEx` with STDP | 10 000 | 370 | 256 | 239 | 1.5 / 1.5 |
| `AdEx` with STDP and normalisation | 10 000 | 390 | 281 | 262 | 1.4 / 1.5 |
| `AdEx` with STDP, STP and iSTDP | 10 000 | 353 | 267 | 242 | 1.3 / 1.5 |
| `AdEx`, four receptors | 10 000 | 419 | 320 | 289 | 1.3 / 1.4 |
| `Tripod` (NE = 4000) with two `IF` populations | 4 000 (E) | 461 | 350 | 340 | 1.3 / 1.4 |
| `IF`, balanced | 50 000 | 627 | 486 | 393 | 1.3 / 1.6 |
| `IF`, balanced | 10 000 | 102 | 135 | 128 | 0.76 / 0.80 |
| `IF`, balanced | 2 000 | 20.8 | 44.2 | 41.2 | 0.47 / 0.51 |
| 20 populations of 500 to 1000 neurons | 15 000 | 1187 | 1466 | 1467 | 0.81 / 0.81 |
| 8 dense populations (p = 0.4) | 6 000 | 1048 | 1133 | 1118 | 0.92 / 0.94 |

Rules read from the table:

- Heavy neurons (`AdEx`, `Tripod`), plasticity and large networks gain.
- `IF` networks up to about 10 000 neurons, and networks of many small populations, lose: the forks
  of the stages are not repaid by the work they split.
- The gain stops growing beyond 8 threads, because a population has at most 8 chunks.
- Threaded runs keep their workers spinning for as long as they run. Give them dedicated cores:
  a worker that the operating system takes away stalls the whole step. On a loaded machine, repeats of `IF`
  at N = 50 000 and 8 threads ran from 427 to 14 685 ms per simulated second
  [measured, `partition_audit/min_ops_groups.txt`]. Pin the process (`taskset`, one core per physical
  core) or request whole cores from the scheduler.
- `Threads.@spawn` user tasks can each step their own model; Polyester hands a free worker to each
  and falls back to the calling thread when none is free.

## How the work is split

- A population of `N` neurons is cut into batches of 128 neurons, and a chunk is a whole number of
  batches, so that no two chunks write to the same cache line of a `Float32` array.
- The chunk size is `neurons_per_thread` rounded to whole batches (500 gives 512). A population has
  at most 8 chunks: when the setting would give more, the chunks are made larger. A population
  smaller than one chunk runs serially.
- The chunks depend on `N` and the setting only, never on the number of threads. This is why the
  results do not depend on them.
- The chunks run on persistent [Polyester](https://github.com/JuliaSIMD/Polyester.jl) workers
  (`@batch`), which spin during a threaded run and sleep when it ends.
- `foreach_chunk(f, N)` (macro form `@chunks N rng body`) gives the same chunking to your own loops:
  `f(range)` is called once per chunk, must write only the entries of its range and must not allocate.

## Theoretical speed-up

With `c` chunks on `k` threads, the parallel stages take `ceil(c / k) / c` of the serial time, so
their best speed-up is `c / ceil(c / k)`: 8 chunks on 4 threads give 4, and on 6 threads still 4;
5 chunks on 4 threads give 2.5; 6 chunks give 3. Choose `neurons_per_thread` so that the number of
chunks is a multiple of the thread count (4 threads, N = 6000: 1536 gives 4 chunks, 768 gives 8),
or let `set_optimal_neurons_per_thread!` choose it.

The whole step is bounded by Amdahl's law: with a parallel fraction `f` of the serial step and `k`
threads, the speed-up is at most `1 / ((1 - f) + f / k)`. The fork and join and the cache traffic
between cores come on top, so a measured speed-up is lower.

## Threads or processes

A *thread* shares the memory of one Julia process: with `julia -t 8` one simulation uses eight
cores, each working on a chunk of the same populations. A *process* is a separate Julia instance with
its own copy of the model: eight processes run eight different simulations and do not communicate.

Every trial of a parameter search (Optuna) is an independent simulation, so use one single-thread
process per trial (Optuna workers, SLURM array jobs). There is no fork cost, no spinning worker and no
serial remainder, and the throughput grows with the number of processes until their working sets
no longer fit in the cache and they share the memory bandwidth. Threads make one trial finish sooner,
not more trials finish per hour; use them when one simulation is large (see the table above) and its
run time is the bottleneck.

A job that mixes both (`-t 4` per trial, several trials at once) needs `trials x threads` cores in the
cluster request; otherwise the workers compete for cores and, because they spin, the runs become
slower than serial.

## Threading and results

Results are bit-identical for every chunk size, threshold and thread count; the test suite compares
threaded and serial runs bit for bit, including `train!` with plasticity and normalisation. A saved
model does not store the setting: it belongs to the run, not to the model.

## Reference

The docstrings of `neurons_per_thread`, `foreach_chunk`, `set_optimal_neurons_per_thread!` and the
other threading functions are in [Running simulations](simulation.md#API).
