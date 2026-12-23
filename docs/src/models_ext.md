# Model extensions

After this page you can add a population, connection, stimulus or plasticity rule of your own.
`sim!` and `train!` dispatch on the type of each component and of its `param` field (see the step
in [Running simulations](simulation.md)), so a new model is a new type plus the methods the step
calls; often a new parameter type and one method are enough.

## Interface of each component

**Populations** (`<: AbstractPopulation`, parameter `<: AbstractPopulationParameter`)

- Required fields: `N`, `param`, `id`, `name`, `records::Dict` (checked by
  `validate_population_model`; `monitor!` and `record!` store the recordings in `records`).
  A field `fire::Vector{Bool}` is needed to record spikes (`monitor!(p, [:fire])`) and to be the
  presynaptic population of a `SpikingSynapse`. Any other field (`v`, `I`, ...) can be recorded
  with `monitor!`.
- `integrate!(p, param, dt::AbstractFloat)`: advance the state by one step (`dt` arrives in the
  precision of the population, `float_type(p)`).
- `synaptic_target(targets::Dict, post, sym::Symbol, target)`: return `(g, v_post)`, the vector
  into which connections and stimuli add their input and the membrane potential used by
  voltage-dependent plasticity. Needed only if the population receives `SpikingSynapse`s or spiking
  stimuli; there is no generic fallback. Stimuli that write a current (`CurrentStimulus`) read the
  field `sym` directly.
- Optional: `Population(param::MyParameter; kwargs...)` so that `SNN.Population(; param, ...)`
  builds the new type, and `plasticity!`/`update_traces!` methods; the generic fallbacks for
  `AbstractPopulationParameter` do nothing.

**Connections** (`<: AbstractConnection`, parameter `<: AbstractConnectionParameter`)

- Required fields: `param`, `id`, `name`, `records::Dict` (checked by `validate_synapse_model`).
- `forward!(c, param, dt, T)` or the two-argument form `forward!(c, param)`: the generic
  four-argument method calls the two-argument one. This generic method, and the no-op
  `update_traces!` fallback, exist only for parameters that are subtypes of
  `AbstractConnectionParameter`; with any other parameter type `sim!` and `train!` fail with a
  `MethodError`.
- `plasticity!(c, param, dt, T::Time)`: called by `train!` for every connection; there is
  no generic fallback, so define it (it can return `nothing`) if the model is ever run with `train!`.
  `update_traces!` has a no-op fallback.

**Stimuli** (`<: AbstractStimulus`, parameter `<: AbstractStimulusParameter`)

- Required fields: `param`, `id`, `name`, `records::Dict` (checked by `validate_stimulus_model`).
- `stimulate!(s, param, T::Time, dt)`.
- Optional: a `Stimulus(param::MyParameter, post, sym; kwargs...)` method.

**Plasticity rules** for `SpikingSynapse` (`<: LTPParameter` or `<: STPParameter`)

- `plasticityvariables(param, Npre, Npost)`: return the state of the rule, a subtype of
  `PlasticityVariables` with an `active::Vector{Bool}` field (the rule runs only if
  `any(active)`).
- `plasticity!(c, param, vars, dt, T)` (applied after `forward!`) and, if the rule needs it,
  `update_traces!(c, param, vars, dt, T)` (applied before `forward!`). Long-term rules modify
  `c.W`, short-term rules the efficacy `c.ρ`.

Connections read the spikes of a population from its `fire` vector once per step. A population
that already knows which neurons fired can return its own list from `spike_index` (see the API
below).

The existing types in SNNModels are the best templates: see the [Model catalogue](catalogue/index.md).

## Adding a population model: current-based IF

The new types are defined inside `SNNModels` with `@eval`, which is equivalent to adding a file to
`SNNModels.jl/src/populations` and gives access to the internal macros (`@snn_kw`) and types.

A docstring cannot be attached directly to an `@snn_kw struct`; write the docstring above the bare
name of the type and define the struct after it, as below. `@snn_kw` generates a keyword constructor whose defaults may refer to earlier fields. Field types
must be plain names: a parametric type written in place, such as `Vector{Float32}`, is not accepted
by the macro (it fails with `Cannot convert an object of type Expr to an object of type Symbol`).
Declare vector types as type parameters with a default (`Neuron{VFT = Vector{Float32}}`), as the
library models do, or use the aliases `VBT = Vector{Bool}` and `VIT = Vector{Int}` defined in
SNNModels.

```julia
using SpikingNeuralNetworks
using Distributions
SNN.@load_units

@eval SNN.SNNModels begin
    """
        NeuronParameter

    Parameters of a current-based leaky integrate-and-fire neuron.
    """
    NeuronParameter

    @snn_kw struct NeuronParameter <: AbstractPopulationParameter
        R::Float32 = 1GΩ
        El::Float32 = -70.6mV
        Vt::Float32 = -50.4mV
        Vr::Float32 = -70.6mV
        τm::Float32 = 20ms
        τe::Float32 = 10ms
        τi::Float32 = 10ms
    end

    """
        Neuron

    Population of current-based leaky integrate-and-fire neurons. `N`, `param`, `name`, `id`
    and `records` are compulsory; `fire` is needed to record spikes and to project spikes.
    """
    Neuron

    @snn_kw struct Neuron{VFT = Vector{Float32}} <: AbstractPopulation
        param::NeuronParameter = NeuronParameter()
        N::Int = 10
        name::String = "Neuron"
        id::String = randstring(12)
        v::VFT = fill(param.El, N)
        ge::VFT = zeros(Float32, N)
        gi::VFT = zeros(Float32, N)
        fire::VBT = zeros(Bool, N)
        I::VFT = zeros(Float32, N)
        records::Dict = Dict()
    end

    # one forward Euler step; recordings are handled by the simulation loop
    function integrate!(p::Neuron, param::NeuronParameter, dt::AbstractFloat)
        @unpack N, v, ge, gi, fire, I = p
        @unpack R, El, Vt, Vr, τm, τe, τi = param
        @inbounds for i in 1:N
            v[i] += dt / τm * (El - v[i] + R * (ge[i] - gi[i] + I[i]))
            ge[i] -= dt * ge[i] / τe
            gi[i] -= dt * gi[i] / τi
            fire[i] = v[i] >= Vt
            fire[i] && (v[i] = Vr)
        end
    end

    # where SpikingSynapse and spiking stimuli deliver their input
    function synaptic_target(targets::Dict, post::Neuron, sym::Symbol, target = nothing)
        push!(targets, :sym => sym)
        return getfield(post, sym), post.v
    end
end

neuron = SNN.SNNModels.Neuron(N = 1)
current_param = SNN.CurrentNoise(neuron.N; I_base = 20pA, I_dist = Normal(0pA, 20pA))
current_stim = SNN.Stimulus(current_param, neuron, :I)
input = SNN.Stimulus(SNN.PoissonLayer(rate = 10Hz, N = 100), neuron, :ge; conn = (p = 1, μ = 1pA))

SNN.monitor!(neuron, [:v, :fire, :ge, :I], sr = 2kHz)
model = SNN.compose(; neuron, current_stim, input, silent = true)
SNN.sim!(; model, duration = 1000ms)
SNN.spiketimes(neuron)
```

## Adding a stimulus model: Poisson input with refractory period

Here a new parameter type, subtype of `PoissonStimulusParameter`, is enough: the existing
`PoissonStimulus` container and its `Stimulus` constructor are reused, and only a `stimulate!`
method for the new parameter is added. The stimulus adds `μ` to the target of each neuron when
the neuron's Poisson source emits a spike, with an absolute refractory period `ΔT` between
spikes.

```julia
using SpikingNeuralNetworks
SNN.@load_units

@eval SNN.SNNModels begin
    @snn_kw struct PoissonRefractory{VFT = Vector{Float32}} <: PoissonStimulusParameter
        rate::Float32 = 10Hz
        ΔT::Float32 = 2ms                       # absolute refractory period
        μ::Float32 = 1.0f0                      # increment per spike
        N::Int = 100                            # size of the target population
        last_spike::VFT = fill(-Inf32, N)
        active::VBT = [true]
    end

    function stimulate!(p::PoissonStimulus, param::PoissonRefractory, time::Time, dt::AbstractFloat)
        param.active[1] || return
        @unpack rate, ΔT, μ, last_spike = param
        t = get_time(time)
        @inbounds for n in p.neurons
            if t - last_spike[n] > ΔT && rand() < rate * dt
                p.g[n] += μ
                last_spike[n] = t
            end
        end
    end
end

neuron = SNN.Identity(N = 1, name = "Identity Neuron")
stim = SNN.Stimulus(SNN.SNNModels.PoissonRefractory(N = 1, rate = 100Hz, ΔT = 20ms), neuron, :g)
SNN.monitor!(neuron, [:fire])
model = SNN.compose(; neuron, stim, silent = true)
SNN.sim!(; model, duration = 2000ms)
isi = diff(SNN.spiketimes(neuron)[1])
@assert minimum(isi) > 20ms
```

## Adding a synaptic plasticity model: Behavioral time-scale plasticity

Behavioral time-scale plasticity (BTSP) is a non-Hebbian plasticity rule wherein weights are updated based on the time of pre-synaptic activity relative to an instructive signal. The intructive signal takes the form of a plateau potential or complex spike (CS).

Here, we re-implement the BTSP plasticity rule outlined in Madar et al. (2025). A new `BTSPParameter` is defined as a subtype of the `LTPParameter`, and `BTSPVariables` is also defined as a subtype of `LTPVariables`.

Finally, we implement three functions (`BTSP_values_against_GT()`, `Milstein_test()`, and `Test_locality()`) to test the resultant plasticity rule's behavior: 

[1] `BTSP_values_against_GT()` evaluates to `true` if the reconstructed plasticity kernel matches that of simulations in Madar et al. 2025. This checks that `SpikingNeuralNetworks` calls our newly defined correctly, and that there is numerical agreement between this implimentation and published data. 

[2] `Milstein_test()` evaluates to `true` if place fields are relocated to where the CS was delivered. It is modeled off the networks introduced in Milstein et al. (2021) and Madar et al. (2025) Fig3/S13A. It also checks whether the resultant place cell's in-field firing rate is in a reasonable range.

[3] `Test_locality()` evaluates to `true` only if BTSP is modified "locally." That is, given two neurons that receive identical inputs, the weights ONLY change over connections where the post-synaptic cell had a CS. This also ensures eligability traces are "private," meaning that we aren't accidentally triggering plasticity in cells we didn't intend.

References: 

Madar, Antoine D., et al. "Synaptic plasticity rules driving representational shifting in the hippocampus." Nature neuroscience 28.4 (2025): 848-860.

Milstein, Aaron D., et al. "Bidirectional synaptic plasticity rapidly modifies hippocampal representations." Elife 10 (2021): e73046.

```julia
using SpikingNeuralNetworks,Random,StatsBase
SNN.@load_units

@eval SNN.SNNModels begin

    abstract type BTSPParameter <: LTPParameter end
    
    ###
    #Madar, Antoine D., et al. 
    #"Synaptic plasticity rules driving representational shifting in the hippocampus." 
    #Nature neuroscience 28.4 (2025): 848-860.
    ###
    @snn_kw struct BTSPMadar{FT = Float32} <: BTSPParameter
        A_BTSP_pre::FT = 20.0*pA
        A_BTSP_post::FT = 20.0*pA 
        b::FT = 1.1 # b in Eq. 18 of Madar et al. 2025
        τpre_before_post::FT = 1.31*s
        τpost_before_pre::FT = 0.69*s
        p_CS::FT = 0.01 # the probability a presynaptic spike is converted to a complex spike (CS) instructive signal
        W_max::FT = 80.0*pA
        W_min::FT = 0.0*pA
    end

    @snn_kw struct BTSPVariables{VFT = Vector{Float32},IT = Int} <: LTPVariables
        Npost::IT # number of post-synaptic neurons
        Npre::IT # number of pre-synaptic neurons
        pre_trace::VFT = zeros(Float32,Npre) # trace for pre-synaptic signal
        post_trace::VFT = zeros(Float32,Npost) # trace for post-synaptic signal
        active::VBT = [true]
    end

    function plasticityvariables(param::T,Npre,Npost) where {T<:BTSPParameter}
        return BTSPVariables(Npre = Npre, Npost = Npost)
    end

    function plasticity!(c::PT, 
        param::BTSPMadar, 
        vars::BTSPVariables, 
        dt::AbstractFloat, 
        T::Time) where {PT<:AbstractSparseSynapse}
        
        @unpack A_BTSP_pre,A_BTSP_post,b,τpre_before_post,τpost_before_pre,p_CS,W_max,W_min = param
        @unpack Npost,Npre,pre_trace,post_trace = vars

        t = get_time(T)

        # put weights in bounds
        c.W = clamp.(c.W,W_min,W_max)

        # get index of all pre and post neurons which emitted spikes in this time step
        pre_spikes,post_spikes = presynaptic_spikes(c),postsynaptic_spikes(c)
        
        # subsample the post-synaptic spikes
        CS_spikes = post_spikes[rand(length(post_spikes)).<p_CS]
        
        # FIRST use traces to update weights incoming to post-synaptic neurons that experience CS
        # based on spikes that occur before the CS
        for i = CS_spikes
            input_neurons = presynaptic(c,Int64(i))
            for j = input_neurons
                s = indices(c,[j],[i])
                c.W[s] = clamp.(c.W[s] .+ A_BTSP_pre*pre_trace[j],W_min,W_max)
            end
        end

        # THEN for all pre-synaptic spikes apply their weight updates based on post-CS trace
        for i = pre_spikes
            s = postsynaptic_idxs(c,Int64(i))
            c.W[s] = clamp.(c.W[s] .+ A_BTSP_post*b*post_trace[postsynaptic(c,Int64(i))],W_min,W_max)
        end

        # LAST, update traces (add +1 for spikes/CS, then decay)

        for i = 1:Npre
            pre_trace[i] *= exp(-dt/τpre_before_post)
        end

        for i = 1:Npost
            post_trace[i] *= exp(-dt/τpost_before_pre)
        end

        # update pre_trace using pre_synaptic spikes
        for i = pre_spikes
            pre_trace[i] += 1
        end
        # same for post trace
        for i = CS_spikes
            post_trace[i] += 1
        end

        return nothing
    end
end

# a function which computed LTP for pre-CS pair of ΔT separation
function btsp_test(btsp_param; ΔT)
    pre = Identity(N = 1, name = "pre")
    post = Identity(N = 1, name = "post")
    stim_pre = SNN.SNNModels.SpikeTimeStimulusIdentity(pre, :g, param = SpikeTimeParameter([5*s + ΔT], [1]))
    stim_post =  SNN.SNNModels.SpikeTimeStimulusIdentity(post, :g, param = SpikeTimeParameter([5.001*s], [1]))
    w = ones(Float32, 1, 1)
    syn = SNN.SNNModels.SpikingSynapse(pre, post, :g, conn = w, LTPParam = btsp_param)
    syn.g = zeros(Float32, post.N) # transmit into a dummy buffer: post fires only from its stimulus
    model = compose(; pre, post, stim_pre, stim_post, syn, silent = true)
    train!(model = model, duration = 10*s,dt=10*ms)

    return syn.W[1]-1
end

# evaluates to true if result matches to ground truth 
function BTSP_values_against_GT()
    ΔTs = [-4,-2,0,2,4]*s
    ΔWs = zeros(length(ΔTs))

    for (i,ΔT) in enumerate(ΔTs)
        ΔWs[i]=btsp_test(SNN.SNNModels.BTSPMadar(p_CS=1,W_max=2000*pA);ΔT)
    end

    # ground truth Madar Fig. S13 panel A, normalized to max
    # extracted from webplotdigitizer
    Δt_gt = [-4,-2,0,2,4]
    w_max = [0.0468,0.216,1,0.0534,0]
    W_sim = [ΔWs[(ΔTs/1000).==t][1] for t in Δt_gt]/maximum(ΔWs)

    return sqrt(sum((W_sim-w_max).^2)/length(w_max)) < 0.01
end

# Give 2 cells 2 different CS after a few laps, do their place fields move like expected?
function Milstein_test()
    # milstein like place cell network (Madar et al. 2025 Fig3/S13A)
    # params from Table S1, expect Delta Synapse instead of exp synapse
    # and p_CS = 1 since we are triggering it manually at pre-specified times
    # using Identity() cells
    # CS are triggered where the cell was silent initally
    # also, cells recieved identical place-modulated spike inputs
    Random.seed!(123)

    # rate of place field centered at x0
    function gaussian_pf(x,x0,peak_f=10*Hz,σ=18*cm)
        return peak_f*exp(-(x-x0)^2 / (2*σ^2))
    end

    vel = 15*(cm/s)
    total_track_len = 300*cm
    x0s = LinRange(0,300,100)*cm

    vs =  [Dict{Symbol,Any}(:vel => vel,:x0 => x0,:L => total_track_len) for x0 in x0s]

    pf_r(t,v) = gaussian_pf(mod(t*v[:vel],v[:L]),v[:x0])

    E = SNN.IF(N = 2,param = SNN.IFParameter(R = 100*MΩ,
                τm=20*ms,Vt=-54*mV),
            synapse = SNN.DeltaSynapse())
    Ids = SNN.Identity(N=100)
    Id_post = SNN.Identity(N=2)

    pf_params = [SNN.PoissonVariable(variables = v,rate=pf_r) for v in vs]
    stims = [SNN.Stimulus(param, Ids, :ge, neurons = [i]) for (i,param) in enumerate(pf_params)]

    W_init = repeat(reshape(85.0.*exp.(-(vec(1:100).-50).^2 ./ (2*10^2)),1,100),2)
    syn = SNN.SNNModels.SpikingSynapse(Ids, E, :ge; conn = W_init*pA)

    # spike time to trigger CS (p_CS = 1 only during window around this spike)
    param = SNN.SpikeTimeParameter([65*s,75*s], [1,2])
    CS_trigger = SNN.SpikeTimeStimulusIdentity(Id_post, :g; param)

    syn_dummy = SNN.SNNModels.SpikingSynapse(Ids, Id_post, :g, conn = W_init*pA, LTPParam = SNN.SNNModels.BTSPMadar(p_CS=1,W_max=1000*pA))
    syn_dummy.g = zeros(Float32, Ids.N) # transmit into a dummy buffer: post fires only from its stimulus above
    norm_dummy = SNN.SynapseNormalization([syn_dummy]; param = SNN.MultiplicativeNorm(τ = 1s))

    SNN.monitor!([E,Ids,CS_trigger], :fire,sr=100Hz,monitor_time=600*s)

    model = SNN.compose(; E, Ids, stims,syn,CS_trigger,Id_post,syn_dummy,norm_dummy,silent=true)
    SNN.sim!(model, duration = 60*s,dt=10*ms)
    SNN.train!(model, duration = 30*s,dt=10*ms)

    #over write real IF cell's weights using what the dummy neuron learned
    syn.W = syn_dummy.W
    SNN.sim!(model, duration = 70*s,dt=10*ms)

    spike_pos_1 = mod.((SNN.spiketimes(E)[1])*vs[1][:vel],vs[1][:L])
    spike_lap_1 = floor.(SNN.spiketimes(E)[1]/20s)

    spike_pos_2 = mod.((SNN.spiketimes(E)[2])*vs[1][:vel],vs[1][:L])
    spike_lap_2 = floor.(SNN.spiketimes(E)[2]/20s)

    # check where place fields are for neurons
    COM_pre_CS1 = mean(spike_pos_1[spike_lap_1.<4])
    COM_pre_CS2 = mean(spike_pos_2[spike_lap_2.<4])

    COM_post_CS1 = mean(spike_pos_1[spike_lap_1.>5])
    COM_post_CS2 = mean(spike_pos_2[spike_lap_2.>5])

    # are fields at 150 cm initially?, 10 cm of leeway
    pre_check_CS1 = abs(COM_pre_CS1 - 150*cm) < 10*cm
    pre_check_CS2 = abs(COM_pre_CS2 - 150*cm) < 10*cm
    pre_check = pre_check_CS1 & pre_check_CS2

    # are the fields translated to where they should be?
    # CS1 is +5 second new lap, CS2 is +15 new lap
    post_check_CS1 = abs(COM_post_CS1 - (300*(5/20)*cm)) < 10*cm
    post_check_CS2 = abs(COM_post_CS2 - (300*(15/20)*cm)) < 10*cm
    post_check = post_check_CS1 & post_check_CS2

    # auxillary check that firing rates of cells are plausible
    interval = 0:500ms:160*s 
    fr, r = SNN.bin_spiketimes(E;interval)
    fr = fr*2
    max_pre_CS_1 = (maximum(vec(fr[1,r.<90*s])) > 5) & (maximum(vec(fr[1,r.<90*s])) < 100)
    max_pre_CS_2 = (maximum(vec(fr[2,r.<90*s])) > 5) & (maximum(vec(fr[2,r.<90*s])) < 100)

    max_post_CS_1 = (maximum(vec(fr[1,r.>90*s])) > 5) & (maximum(vec(fr[1,r.>90*s])) < 100)
    max_post_CS_2 = (maximum(vec(fr[2,r.>90*s])) > 5) & (maximum(vec(fr[2,r.>90*s])) < 100)

    fr_check = max_pre_CS_1 & max_pre_CS_2 & max_post_CS_1 & max_post_CS_2
    
    return pre_check & post_check & fr_check
end

function Test_locality()
    # check private/locality of rule
    # Initally, all weights 85*pA. Id_pre[1] fires in window between 1-2 s
    # Id_pre[2] fires in window between 11-12 s
    # Id_post[1] fires at 1.5 s, Id_post[2] fires at 11.5 s
    # if local, then ONLY Id_pre[1]->Id_post[1] and Id_pre[2]->Id_post[2] will LTP
    # assures that connections change like we expect (ie rule out non-local interactions)
    Random.seed!(123)
    # pop 1 goes off, then pop 2 10 s seconds later
    param1 = SNN.PoissonInterval(rate = 5Hz, intervals = [[1s, 2s]])
    param2 = SNN.PoissonInterval(rate = 5Hz, intervals = [[11s, 12s]])
    Id_pre = SNN.Identity(N=2)

    # neuron 1 fires CS in pop 1 window, neuron 2 in pop 2
    Id_post = SNN.Identity(N=2)

    stim1 = SNN.Stimulus(param1, Id_pre, :ge,neurons=[1])
    stim2 = SNN.Stimulus(param2, Id_pre, :ge,neurons=[2])

    # spike time to trigger CS (p_CS = 1 only during window around this spike)
    param = SNN.SpikeTimeParameter([1.5*s,11.5*s], [1,2])
    CS_trigger = SNN.SpikeTimeStimulusIdentity(Id_post, :g; param)

    syn_dummy = SNN.SNNModels.SpikingSynapse(Id_pre, Id_post, :g, conn = (p = 1, μ=85*pA), 
                LTPParam = SNN.SNNModels.BTSPMadar(p_CS=1,W_max=1000*pA))
    syn_dummy.g = zeros(Float32, Id_post.N) # transmit into a dummy buffer: post fires only from its stimulus above

    model = SNN.compose(;Id_pre,stim1,stim2,syn_dummy,CS_trigger,Id_post,silent=true)

    SNN.monitor!([Id_pre,Id_post], :fire,sr=100Hz,monitor_time=600*s)
    SNN.train!(model, duration = 20*s,dt=10*ms)

    is_LTP_1_to_1 = (syn_dummy.W[SNN.indices(syn_dummy, [1], [1])][1] - 85*pA) > 2*pA # 2 pA wiggle room
    is_LTP_2_to_2 = (syn_dummy.W[SNN.indices(syn_dummy, [2], [2])][1] - 85*pA) > 2*pA # 2 pA wiggle room

    is_SAME_1_to_2 = abs(syn_dummy.W[SNN.indices(syn_dummy, [1], [2])][1] - 85*pA) <= 2*pA # 2 pA wiggle room
    is_SAME_2_to_1 = abs(syn_dummy.W[SNN.indices(syn_dummy, [2], [1])][1] - 85*pA) <= 2*pA # 2 pA wiggle room

    return is_LTP_1_to_1 & is_LTP_2_to_2 & is_SAME_1_to_2 & is_SAME_2_to_1
end

# using @assert macro to see if our tests all evaluate to true 
@assert BTSP_values_against_GT()
@assert Milstein_test()
@assert Test_locality()
```



## Internals: spike lists

```@meta
CurrentModule = SNNModels
```

```@autodocs
Modules = [SNNModels]
Pages   = ["populations/spike_index.jl"]
```
