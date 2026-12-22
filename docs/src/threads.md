# Threads and multicore

```@meta
CurrentModule = SNNModels
```

One simulation can use several cores. Threading is **off by default**, and results are bit-identical
with any setting.

**Use it for large networks, heavy neurons and plasticity.** Networks of simple neurons up to about
10 000 neurons run faster without it (see [Limits](#Limits)).

## Switch it on

Start Julia with several threads (`julia -t 8`) and let the library find the best setting:

```@example threads
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 2000)
drive = SNN.Stimulus(SNN.PoissonFixed(rate = 2kHz), E, :ge)
model = SNN.compose(; E, drive, silent = true)

SNN.set_optimal_neurons_per_thread!(model; verbose = false)   # add train = true for a plastic network
SNN.sim!(model, 100ms)
SNN.neurons_per_thread()                                      # the setting that was chosen, 0 = off
```

The search runs on a copy of the model and takes a few seconds. It chooses "off" when threads do not
help. Run it on the machine and with the number of threads of the real simulation, and on a network
in its normal state of activity.

To choose the setting yourself:

```@example threads
SNN.sim!(model, 100ms; neurons_per_thread = 512)    # this run only (also train!)
SNN.set_neurons_per_thread!(512)                    # every following run
SNN.set_neurons_per_thread!(0)                      # off
```

## Limits

Milliseconds per simulated second, on an Intel Xeon w5-3425 with `neurons_per_thread = 512`:

| Network | Neurons | Serial | 4 threads | 8 threads |
|---|---|---|---|---|
| `AdEx` with STDP | 50 000 | 2574 | 962 | **701** |
| `AdEx` with STDP | 10 000 | 370 | 256 | **239** |
| `AdEx` with STDP, short-term plasticity and iSTDP | 10 000 | 353 | 267 | **242** |
| `AdEx` with receptor synapses | 10 000 | 419 | 320 | **289** |
| `Tripod` with inhibitory `IF` neurons | 4 000 + 1 000 | 461 | 350 | **340** |
| `IF` | 50 000 | 627 | 486 | **393** |
| `IF` | 10 000 | **102** | 135 | 128 |
| `IF` | 2 000 | **21** | 44 | 41 |
| 20 small `IF` populations | 15 000 in total | **1187** | 1466 | 1467 |

- A population uses at most 8 cores.
- Give the simulation its own cores. A threaded run waits for its slowest core, so another program on
  one of them can slow the whole run down many times.

## Threads or processes

| You want | Use |
|---|---|
| one large simulation to finish sooner | threads |
| many simulations (parameter search, repeats) | one process with one thread per simulation |

Separate processes lose no time to synchronisation, so they give more simulations per hour. When you
combine both, reserve `processes x threads` cores.

## What runs in parallel

| Part of a step | Threaded |
|---|---|
| Update of `IF`, `AdEx`, `GLIF`, `Identity`, `Tripod`, `BallAndStick`, `Multipod` | yes |
| Spike delivery of `SpikingSynapse` | yes |
| STDP rules, `iSTDPRate`, short-term plasticity, `SynapseNormalization` | yes |
| Weight updates of `vSTDP` and `iSTDPPotential`, `AggregateScaling` | no |
| Other populations, stimuli, recording | no |

The neurons of a population are split into chunks of `neurons_per_thread` neurons, rounded to multiples
of 128 (at most 8 chunks). A synapse is split by its target neurons, and only when it has enough work:
`SNNModels.SYN_MIN_OPS[]` is the number of synapses reached by spikes in one step from which it pays
(default 3000). `set_optimal_neurons_per_thread!` chooses both numbers.

A chunk is the unit of work of a thread, so 8 chunks on 6 threads are no faster than on 4. To set the chunks by
hand, choose their number as a multiple of the number of threads: 6000 neurons on 4 threads are 4 chunks with
`neurons_per_thread = 1536`.

To thread a loop of your own model, use `foreach_chunk` (see the
[API](simulation.md#API)).
