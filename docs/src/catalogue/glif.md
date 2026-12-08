# Generalized leaky integrate-and-fire neurons: `GLIF`

```@meta
CurrentModule = SNNModels
```

`GLIF` implements the point models of the Allen Cell Types Database (Teeter et al. 2018), levels 1 to 5, with the
validation rules of NEST `glif_psc`. Parameters can differ across the neurons of one population, so a network of many
cell types needs one population, not one per type. The default synapse is `AlphaCurrentSynapse`
([Synapse and receptor models](synapses.md)). Added in SNNModels 2.4.0; heterogeneous parameters in 2.5.0.

| Model | Reference | Integration |
|:------|:----------|:------------|
| `GLIF` | Teeter et al. (2018), Nat. Commun. 9:709, [10.1038/s41467-017-02717-4](https://doi.org/10.1038/s41467-017-02717-4) | exact for an input held at its step mean |

## Levels

The level is selected by three flags of `GLIFParameter` (`GLIFParameter(level)` sets them; other combinations are an
`ArgumentError`):

| level | model | `spike_dependent_threshold` | `after_spike_currents` | `adapting_threshold` |
|:--|:--|:--|:--|:--|
| 1 | LIF | false | false | false |
| 2 | LIF-R | true | false | false |
| 3 | LIF-ASC | false | true | false |
| 4 | LIF-R-ASC | true | true | false |
| 5 | LIF-R-ASC-A | true | true | true |

`glif_level(param)` returns the level of a parameter object. The equations, the fields with their defaults and units, and the
validation rules are in the docstrings of `GLIFParameter` and `GLIF` below.

## Example

```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.GLIF(N = 10, param = SNN.GLIFParameter(5))
E.I .= 150pA
SNN.monitor!(E, [:v, :θ, :fire])
SNN.sim!([E]; duration = 500ms)
```

## Heterogeneous parameters

Every numeric field of `GLIFParameter` takes one of three forms, and the forms can be mixed field by field:

| Form | Meaning |
|:-----|:--------|
| scalar | the same value for every neuron |
| vector | one value per neuron |
| `Indexed(table, index)` | a table with one row per parameter set and, for each neuron, the row it uses |

The after-spike-current fields (`asc_init`, `asc_k`, `asc_amp`, `asc_r`) hold one entry per current: a vector (the same for all
neurons), a matrix `N x n_asc` or an `Indexed` table with `n_asc` columns. The level flags and `n_asc` are common to the population.

`GLIFParameter(table, index)` builds the `Indexed` form from a vector of `GLIFParameter` sets. `sample_rows(rng, nsets, N)` draws
the row of each neuron. The time constants of `AlphaCurrentSynapse` and `DoubleAlphaCurrentSynapse` take the same three forms;
pass the same `index` to the neuron parameter and to the synapse so that they share the map.

```julia
using SpikingNeuralNetworks, Random
SNN.@load_units
table = [SNN.GLIFParameter(3; C = 50.0), SNN.GLIFParameter(3; C = 80.0, gl = 10.0)]   # two cell types
index = SNN.sample_rows(MersenneTwister(1), 2, 100)                                    # type of each neuron
E = SNN.GLIF(N = 100, param = SNN.GLIFParameter(table, index),
             synapse = SNN.AlphaCurrentSynapse([2.0 8.0; 3.0 10.0], index))
```

The step coefficients (exponentials of the step) are computed once per table row, or per neuron for vector fields, and again when
`dt` changes. After editing the arrays of `param` in place, call `refresh_coefficients!(E)`.

!!! warning "Breaking change in SNNModels 2.5.0"
    `GLIFParameter` has one type parameter per field (`GLIFParameter{FT,...}`) and the keyword `VFT` of its constructor is
    dropped: `GLIFParameter(; FT = Float32)` sets the precision. Code that names the old type parameters needs the new ones.
    `AlphaCurrentSynapse`, `AlphaCurrentSynapseVars` and `GLIF` have more type parameters, and `SpikingSynapse` and the three
    stimuli (`PoissonStimulus`, `SpikeTimeStimulus`, `PoissonStimulusLayer`) have the type parameter `GT`. Files written by
    SNNModels 2.4.0 still load, see [Saving and loading](../api_reference.md#Saving-and-loading).

## Importing models from Allen and NEST

`glif_parameter_from_allen` converts an Allen `neuron_config` dictionary (SI units, the `coeffs` applied) to a `GLIFParameter`;
`glif_parameter_from_nest` and `glif_synapse_from_nest` do the same for a NEST or BMTK `glif_psc` dictionary and its receptors
`tau_syn`. The caller parses the JSON file; the functions take the resulting dictionary.

## API

### Neuron and parameters

```@autodocs
Modules = [SNNModels]
Pages   = ["generalized_if/glif/glif.jl", "generalized_if/glif/glif_parameter.jl"]
```

### Conversion from Allen and NEST

```@autodocs
Modules = [SNNModels]
Pages   = ["generalized_if/glif/allen_conversion.jl"]
```

### Parameter forms (`Cst`, `Indexed`, row maps)

```@autodocs
Modules = [SNNModels]
Pages   = ["utils/het.jl"]
```
