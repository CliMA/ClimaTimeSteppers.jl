export LieTrotterGodunov, StrangMarchuk, DirectStep

#####
##### Operator splitting. See docs/src/algorithm_formulations/operator_splitting.md.
#####

"""
    OperatorSplittingAlgorithm

Supertype of the operator splitting methods,
which advance the operators of an [`OperatorSplitFunction`](@ref) one after another.

Subtypes:
- [`LieTrotterGodunov`](@ref): first order.
- [`StrangMarchuk`](@ref): second order.
"""
abstract type OperatorSplittingAlgorithm <: TimeSteppingAlgorithm end

"""
    LieTrotterGodunov(algs::Tuple)

First-order operator splitting method.

Each step advances the operators of an [`OperatorSplitFunction`](@ref) in order,
each over the whole step `[t, t + dt]`.
The algorithm `algs[i]` advances the operator `fs[i]`.

# Examples
```julia
import ClimaTimeSteppers as CTS

f_physics = CTS.StepFunction(physics_step!)
f = CTS.OperatorSplitFunction((f_dynamics, f_physics); cache!)
prob = CTS.ODEProblem(f, u0, tspan, p)
alg_dynamics = IMEXAlgorithm(ARS343(), NewtonsMethod())
alg_physics = DirectStep()
alg = LieTrotterGodunov((alg_dynamics, alg_physics))
```

See also [`StrangMarchuk`](@ref).
"""
struct LieTrotterGodunov{A <: Tuple} <: OperatorSplittingAlgorithm
    algs::A
end

"""
    StrangMarchuk(algs::Tuple)

Second-order operator splitting method.

Each step advances the operators of an [`OperatorSplitFunction`](@ref) over half a step
in order, the last operator over the whole step,
and the others again over half a step in reverse order.
For two operators `A` and `B`, a step is `A(t, dt/2)`, `B(t, dt)`, `A(t + dt/2, dt/2)`.
The algorithm `algs[i]` advances the operator `fs[i]`.
With more than one operator, an `ITime` step must divide exactly by 2.

# Examples
```julia
f = CTS.OperatorSplitFunction((f_physics, f_dynamics); cache!)
alg = StrangMarchuk((alg_physics, alg_dynamics))
```

See also [`LieTrotterGodunov`](@ref).
"""
struct StrangMarchuk{A <: Tuple} <: OperatorSplittingAlgorithm
    algs::A
end

"""
    DirectStep()

Algorithm that advances a [`StepFunction`](@ref) by one call of its `step!` per step.

After each step, the `cache!` of the `StepFunction` runs according to its `update_cache`.
"""
struct DirectStep <: TimeSteppingAlgorithm end

struct DirectStepCache end

function init_cache(prob, ::DirectStep; kwargs...)
    prob.f isa StepFunction ||
        throw(
            ArgumentError(
                "`DirectStep` advances a `StepFunction`, got a $(typeof(prob.f))",
            ),
        )
    return DirectStepCache()
end

function step_u!(integrator, ::DirectStepCache)
    (; u, p, t, dt) = integrator
    f = integrator.sol.prob.f
    f.step!(u, p, t, dt)
    needs_update!(f.update_cache, EndOfStepSignal()) && f.cache!(u, p, t + dt)
    return u
end

"""
    OperatorSplittingCache{C}

Workspace of an [`OperatorSplittingAlgorithm`](@ref).

# Fields
- `children`: one integrator per operator.
  All integrators share the state array of the parent integrator.
"""
struct OperatorSplittingCache{C <: Tuple}
    children::C
end

function init_cache(prob, alg::OperatorSplittingAlgorithm; dt, kwargs...)
    f = prob.f
    f isa OperatorSplitFunction || throw(
        ArgumentError(
            "The function of an operator splitting method must be an `OperatorSplitFunction`",
        ),
    )
    length(f.fs) == length(alg.algs) || throw(
        ArgumentError(
            "The operator splitting method has $(length(alg.algs)) algorithms for \
             $(length(f.fs)) operators",
        ),
    )
    # Raise an error at setup if an `ITime` step does not divide exactly by 2.
    alg isa StrangMarchuk && length(f.fs) > 1 && dt / 2
    children = map(f.fs, alg.algs) do fi, algi
        init(ODEProblem(fi, prob.u0, prob.tspan, prob.p), algi; dt, save = false, kwargs...)
    end
    return OperatorSplittingCache(children)
end

"""
    advance_operator!(child, f, t, h, refresh)

Advance the integrator `child` of the operator `f` over `[t, t + h]` with one step.

When `refresh` is `true`, the cache update of `f` runs at the state before the step.
"""
@inline function advance_operator!(child, f, t, h, refresh)
    entry = refresh_hook(f)
    refresh && !isnothing(entry) && entry(child.u, child.p, t)
    child.t = t
    child.dt = h
    step_u!(child, child.cache)
    child.t = t + h
    return nothing
end

"""
    advance_in_order!(children, fs, t, h, refresh_first)

Advance the operators `fs` in order, each over `[t, t + h]`.

Every operator except the first runs its cache update before its step.
The first runs it when `refresh_first` is `true`.
"""
@inline advance_in_order!(::Tuple{}, ::Tuple{}, t, h, refresh_first) = nothing
@inline function advance_in_order!(children::Tuple, fs::Tuple, t, h, refresh_first)
    advance_operator!(first(children), first(fs), t, h, refresh_first)
    return advance_in_order!(Base.tail(children), Base.tail(fs), t, h, true)
end

split_step!(::LieTrotterGodunov, children, fs, t, dt) =
    advance_in_order!(children, fs, t, dt, false)

function split_step!(::StrangMarchuk, children, fs, t, dt)
    length(children) == 1 && return advance_in_order!(children, fs, t, dt, false)
    h = dt / 2
    front_children, front_fs = Base.front(children), Base.front(fs)
    advance_in_order!(front_children, front_fs, t, h, false)
    advance_operator!(last(children), last(fs), t, dt, true)
    return advance_in_order!(reverse(front_children), reverse(front_fs), t + h, h, true)
end

"""
    finish_split_step!(f, u, p, t)

Run the end-of-step hooks of the [`OperatorSplitFunction`](@ref) `f` at the state `u`.

The hooks are `dss!`, `constrain_state!` and the cache update, in that order.
"""
function finish_split_step!(f::OperatorSplitFunction, u, p, t)
    f.dss!(u, p, t)
    needs_update!(f.update_constrain_state, EndOfStepSignal()) &&
        f.constrain_state!(u, p, t)
    hook = refresh_hook(f)
    needs_update!(f.update_cache, EndOfStepSignal()) && !isnothing(hook) && hook(u, p, t)
    return nothing
end

function step_u!(integrator, cache::OperatorSplittingCache)
    (; u, p, t, dt, alg) = integrator
    f = integrator.sol.prob.f
    split_step!(alg, cache.children, f.fs, t, dt)
    finish_split_step!(f, u, p, t + dt)
    return u
end
