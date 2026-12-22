"""
    SpikingNeuralNetworks

Umbrella package of the JuliaSNN ecosystem. It loads and re-exports `SNNModels` (models,
simulation, recording, analysis), `SNNPlots` (plotting) and `SNNUtils` (stimulation protocols,
analysis and classifiers), defines the alias `SNN = SpikingNeuralNetworks`, applies the SNNPlots
Makie theme (`@makie_default`) and loads the unit constants (`@load_units`) at load time.

All exported SNNModels names are reachable as `SNN.<name>` (e.g. `SNN.IF`, `SNN.sim!`, `SNN.TripodPaper`).

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 100)
model = SNN.compose(; E, silent = true)
SNN.sim!(model, 100ms)
```
"""
module SpikingNeuralNetworks

    using SNNModels
    using SNNPlots
    using SNNUtils

    export SNNModels, SNNPlots, SNNUtils

    SNN = SpikingNeuralNetworks
    export SNN

    """
        DOCS_ASSETS_PATH

    Absolute path of `docs/src/assets` in the SpikingNeuralNetworks package directory (figures
    used by the documentation and the examples).
    """
    DOCS_ASSETS_PATH =
        joinpath(dirname(dirname(pathof(SpikingNeuralNetworks))), "docs", "src", "assets")
    export DOCS_ASSETS_PATH

    export SNNPlots, vecplot, raster, vecplot!, raster!, @makie_default, okabe_ito_10

    @makie_default
    @load_units
    
    ## from SNNUtils
    export SNNUtils, SVCtrain

    ## Components from SNNModels
    export AdExParameter, DendNeuronParameter, DoubleExpSynapse,
    ExtendedIFParameter, GABAergic, Glutamatergic, IFParameter, Identity,
    MarkramSTPParameter, MultiplicativeNorm, NMDAVoltageDependency, NoLTP, NoSTP, PoissonPopulation,
    PoissonParameter, Population, PostSpike, Receptor, ReceptorSynapse, ReceptorVoltage,
    Receptors, SingleExpSynapse, SpikeTimeParameter, SpikeTimeStimulus, SpikeTimeStimulusParameter, SpikingSynapse, SpikingSynapseParameter, TripodParameter, iSTDPPotential, iSTDPRate, vSTDPParameter, vSTDPDenseParameter,
    PoissonLayer, Stimulus, SpikingSynapse, Population, StimulusGroup, MultiCompartmentStimulusGroup

    export MarkramSTPParameterHet, MarkramSTPParameter

    ## `Poisson` was renamed `PoissonPopulation` in SNNModels 2.6.0. The old name stays as an alias
    ## of the same type, NOT exported: an exported `Poisson` would clash with `Distributions.Poisson`.
    ## It points at `PoissonPopulation` (not at the deprecated `SNNModels.Poisson`) to stay silent.
    const Poisson = SNNModels.PoissonPopulation

    ## Tripod configurations and synapse sets from SNNModels (2.1.0)
    export TripodPaper, PaperScheme, HeunScheme, AbstractTripodScheme,
    DuarteGluDend, TripodDendSynapseMouse, MouseNMDA, EyalNMDA32,
    TripodSomaSynapsePaper, TripodDendSynapsePaper, TripodDendSynapsePaperMouse

    ## Multipod (SNNModels 2.3.0)
    export Multipod, MultipodParameter, MultipodPaper, declare_multipod, set_dendrite_length!

    
    ## Functions from SNNModels
    export asynchronous_state, bin_spiketimes, clear_monitor!, clear_records!, compose, compute_connections, firing_rate, get_time,  load_model, matrix, monitor!, name, place_populations, record, record!, reset_time!, sample_inputs, save_model, set_plasticity!, str_name,     train!, update_spikes!, SNNload, SNNsave, compose, sim!, set_plasticity!, change_plasticity!, update_traces!, set_STP!, set_LTP!, matrix_record

    ## Perturbation API from SNNModels
    export modelcopy, perturbation_test, perturbation_record, perturbation_windows,
           compact_perturbation_records!, PerturbationStore, PerturbationSpikeStore,
           clear_perturbation_records!, clear_perturbation_monitor!

    export @update, @update!, @load_units
end
