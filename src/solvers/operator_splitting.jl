export LieTrotterGodunov, StrangMarchuk, DirectStep

#####
##### Operator splitting. See docs/src/algorithm_formulations/operator_splitting.md.
#####

"""
    OperatorSplittingAlgorithm

Supertype of the operator splitting methods.

An operator splitting method advances the operators of an [`OperatorSplitFunction`](@ref)
one after another.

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
- `integrators`: one integrator per operator.
  All integrators share the state array of the parent integrator.
"""
struct OperatorSplittingCache{C <: Tuple}
    integrators::C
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
    foreach(check_operator, f.fs, alg.algs)
    # `init` makes `dt` negative for a reversed time span, also for each operator.
    abs_dt = dt > zero(dt) ? dt : -dt
    # Half of any whole number of units of `dt` is exact in the type of half of one unit.
    operator_dt = alg isa StrangMarchuk ? oftype(oneunit(abs_dt) / 2, abs_dt) : abs_dt
    integrators = map(f.fs, alg.algs) do fi, algi
        init(
            ODEProblem(fi, prob.u0, prob.tspan, prob.p), algi;
            dt = operator_dt, save = false, kwargs...,
        )
    end
    return OperatorSplittingCache(integrators)
end

"""
    check_operator(f, alg)

Throw an `ArgumentError` if the operator `f` cannot be advanced by the algorithm `alg`.

A `StepFunction` needs [`DirectStep`](@ref), an [`OperatorSplitFunction`](@ref) needs an
operator splitting method, and a [`SplitFunction`](@ref) needs [`Multirate`](@ref).
"""
check_operator(f, alg) = nothing
check_operator(f::StepFunction, alg) =
    alg isa DirectStep || operator_error(f, alg, "`DirectStep`")
check_operator(f::OperatorSplitFunction, alg) =
    alg isa OperatorSplittingAlgorithm ||
    operator_error(f, alg, "`LieTrotterGodunov` or `StrangMarchuk`")
check_operator(f::SplitFunction, alg) =
    alg isa Multirate || operator_error(f, alg, "`Multirate`")
check_operator(f::ClimaODEFunction, alg) =
    alg isa Union{DirectStep, OperatorSplittingAlgorithm, Multirate} &&
    operator_error(f, alg, "an algorithm for a `ClimaODEFunction`, such as `IMEXAlgorithm`")
operator_error(f, alg, needed) = throw(
    ArgumentError(
        "An operator of type `$(nameof(typeof(f)))` needs $needed, got a \
         `$(nameof(typeof(alg)))`",
    ),
)

"""
    advance_operator!(integ, f, t, h, refresh)

Advance the integrator `integ` of the operator `f` over `[t, t + h]` with one step.

When `refresh` is `true`, the cache update of `f` runs at the state before the step.
"""
@inline function advance_operator!(integ, f, t, h, refresh)
    entry = refresh_hook(f)
    refresh && !isnothing(entry) && entry(integ.u, integ.p, t)
    integ.t = t
    integ.dt = h
    step_u!(integ, integ.cache)
    integ.t = t + h
    return nothing
end

"""
    advance_in_order!(integrators, fs, t, h, refresh_first)

Advance the operators `fs` in order, each over `[t, t + h]`.

Every operator except the first runs its cache update before its step.
The first runs it when `refresh_first` is `true`.
"""
@inline advance_in_order!(::Tuple{}, ::Tuple{}, t, h, refresh_first) = nothing
@inline function advance_in_order!(integrators::Tuple, fs::Tuple, t, h, refresh_first)
    advance_operator!(first(integrators), first(fs), t, h, refresh_first)
    return advance_in_order!(Base.tail(integrators), Base.tail(fs), t, h, true)
end

split_step!(::LieTrotterGodunov, integrators, fs, t, dt) =
    advance_in_order!(integrators, fs, t, dt, false)

function split_step!(::StrangMarchuk, integrators, fs, t, dt)
    length(integrators) == 1 && return advance_in_order!(integrators, fs, t, dt, false)
    dt = oftype(first(integrators).dt, dt)
    h = dt * (one(dt) / 2)
    h + h == dt || throw(
        ArgumentError(
            "The step $dt of a `StrangMarchuk` method has no exact half step, \
             because its period is several units of time",
        ),
    )
    front_integrators, front_fs = Base.front(integrators), Base.front(fs)
    advance_in_order!(front_integrators, front_fs, t, h, false)
    advance_operator!(last(integrators), last(fs), t, dt, true)
    return advance_in_order!(reverse(front_integrators), reverse(front_fs), t + h, h, true)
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
    split_step!(alg, cache.integrators, f.fs, t, dt)
    finish_split_step!(f, u, p, t + dt)
    return u
end
