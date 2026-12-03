export AbstractClimaODEFunction
export ClimaODEFunction, ForwardEulerODEFunction, StepFunction, OperatorSplitFunction

"""
    AbstractClimaODEFunction

Abstract supertype for ODE function wrappers in ClimaTimeSteppers.

Subtypes:
- [`ClimaODEFunction`](@ref): IMEX / Rosenbrock tendency container.
"""
abstract type AbstractClimaODEFunction end

"""
    ClimaODEFunction(; T_imp!, [dss!], [constrain_state!], [initialize_imp!], [cache!], [cache_imp!], [initialize!])
    ClimaODEFunction(; T_exp!, [T_lim!], [T_imp!], [lim!], [dss!], [constrain_state!], [initialize_imp!], [cache!], [cache_imp!], [initialize!])
    ClimaODEFunction(; T_exp_T_lim!, [T_imp!], [lim!], [dss!], [constrain_state!], [initialize_imp!], [cache!], [cache_imp!], [initialize!])

Container for the tendency and auxiliary functions of the IMEX and Rosenbrock algorithms.

Tendencies set to `nothing` are skipped.
Without `T_exp!`, `T_lim!` and `T_exp_T_lim!`,
`IMEXAlgorithm` allocates no explicit stage tendencies.

# Keyword Arguments

**Tendency functions** (at least one must be provided):
- `T_exp!(du, u, p, t)`: explicit tendency (not limited).
- `T_lim!(du, u, p, t)`: explicit tendency passed through the limiter.
- `T_exp_T_lim!(du_exp, du_lim, u, p, t)`: fused alternative to separate `T_exp!`/`T_lim!`.
- `T_imp!`: implicit tendency — typically an [`ClimaTimeSteppers.ODEFunction`](@ref) carrying Jacobian info.
- `T_post_imp!(du, u, p, t)`: extra tendency evaluated at the Newton-solved stage
    state `U*` and applied as `U ← U* + dtγ · du`. This is *Lie-Trotter
    operator splitting* that approximates the fully-implicit stage equation
    `U = U_start + dtγ · (T_imp(U) + T_post_imp(U))` when including
    `T_post_imp` in the Newton residual and/or the Jacobian is inconvenient,
    expensive, or numerically fragile (e.g., upwind corrections where the sign
    of a velocity may flip during the Newton step). Instead, we solve
    `U' = U_start + dtγ · T_imp(U')` with Newton and correct
    `U ← U' + dtγ · T_post_imp(U')`. The splitting error at the stage is
    `−dtγ² · (J_imp + J_post) · T_post_imp(U*)`, i.e.
    `O(dtγ² · ‖T_post_imp‖ · ‖J‖)`; because the coefficient scales with
    `‖T_post_imp‖` rather than the whole `‖T_imp + T_post_imp‖`, it is smaller
    than what a quasi-Newton solve with the same partial Jacobian would give at
    `max_iters = 1`. The splitting error does not vanish with additional
    Newton iterations, so including this option is best reserved for
    `T_post_imp` terms whose magnitude is genuinely small (grid-scale flux
    corrections, weak nonlinear closures). The correction is folded into
    `T_imp[i]` for downstream stage assembly, but does NOT participate in the
    linear solve.

**Auxiliary functions** (default to no-ops):
- `lim!(u, p, t, u_ref)`: limiter applied after incrementing `u` from `u_ref` by `T_lim!`.
- `dss!(u, p, t)`: direct stiffness summation (spectral element continuity).
- `constrain_state!(u, p, t)`: applies physical constraints to `u`; fired at points
    controlled by `update_constrain_state` (defaults to every `EndOfStep`).
- `initialize_imp!(u, p, γdt)`: called once per implicit stage to set up the Newton solve.
- `cache!(u, p, t)`: update the parameter cache `p` to reflect state `u`; fired at
    points controlled by `update_cache` (defaults to every `EndOfStage`).
- `cache_imp!(u, p, t)`: update cache components needed by `T_imp!` (defaults to `cache!`).
- `initialize!(u, p, t)`: update the parameter cache `p` at the state that an integration of
    the function starts from (defaults to `cache!`).
    [`init`](@ref) calls it once,
    and the step-exchange methods of [`Multirate`](@ref) call it at the start of each sub-cycle.
    Unlike `initialize_imp!`, it runs once per integration, not once per implicit stage.

**Update-signal handlers** (control when `cache!` / `constrain_state!` fire):
- `update_cache::UpdateSignalHandler`: policy for `cache!` (default: `UpdateEvery(EndOfStage)`).
- `update_constrain_state::UpdateSignalHandler`: policy for `constrain_state!`
    (default: `UpdateEvery(EndOfStep)`).

Use `UpdateEvery(EndOfStep)` to fire only at step end, `UpdateEvery(EndOfStage)` at
every state-ready-for-tendency-eval point, or `UpdateEvery(WithDSS)` immediately
before every `dss!` call (useful when constraints must be enforced on every
DSS-going state, including pre-implicit and post-`initialize_imp!` states).
Use `UpdateEveryN(n, ...)` to skip every N-th call; see [`UpdateSignalHandler`](@ref).

# Fields
- `T_exp_T_lim!`: fused explicit tendency function (built from `T_exp!`/`T_lim!` at construction).
- `T_imp!`: implicit tendency function (or `nothing`).
- `T_post_imp!`: post-Newton correction tendency function (or `nothing`).
- `lim!`: monotonicity limiter.
- `dss!`: direct stiffness summation operator.
- `constrain_state!`: physical-constraint enforcer.
- `initialize_imp!`: implicit-stage initializer.
- `cache!`: parameter cache updater.
- `cache_imp!`: implicit-specific cache updater.
- `initialize!`: cache updater at the start of an integration.
- `update_cache`: signal-handler policy for `cache!`.
- `update_constrain_state`: signal-handler policy for `constrain_state!`.
- `HasLim` (type parameter): `true` when the limiter path should be used.
- `HasExp` (type parameter): `true` when there is an explicit tendency.
- `HasExpLim` (type parameter): `true` when there is a fused explicit/limiter tendency.
- `HasImp` (type parameter): `true` when there is an implicit tendency.
- `HasPostImp` (type parameter): `true` when there is a post-Newton correction tendency.

Internally, `T_exp!` and `T_lim!` are merged into a single `T_exp_T_lim!`
at construction time.

# Examples
```julia
import ClimaTimeSteppers as CTS

# Explicit-only problem
T_exp!(du, u, p, t) = (du .= -u)
f = ClimaODEFunction(; T_exp!)

# IMEX problem with implicit Jacobian
T_imp = CTS.ODEFunction(T_imp!; jac_prototype = W, Wfact = Wfact!)
f = ClimaODEFunction(; T_exp!, T_imp! = T_imp)
```
"""
struct ClimaODEFunction{
    TEL,
    TI,
    TPI,
    L,
    D,
    CS,
    IS,
    C,
    CI,
    IN,
    UC,
    UCS,
    HasLim,
    HasExp,
    HasExpLim,
    HasImp,
    HasPostImp,
} <:
       AbstractClimaODEFunction
    T_exp_T_lim!::TEL
    T_imp!::TI
    T_post_imp!::TPI
    lim!::L
    dss!::D
    constrain_state!::CS
    initialize_imp!::IS
    cache!::C
    cache_imp!::CI
    initialize!::IN
    update_cache::UC
    update_constrain_state::UCS
    function ClimaODEFunction(;
        T_exp_T_lim! = nothing,
        T_lim! = nothing,
        T_exp! = nothing,
        T_imp! = nothing,
        T_post_imp! = nothing,
        lim! = Returns(nothing),
        dss! = Returns(nothing),
        constrain_state! = Returns(nothing),
        initialize_imp! = Returns(nothing),
        cache! = Returns(nothing),
        cache_imp! = cache!,
        initialize! = cache!,
        update_cache::UpdateSignalHandler = UpdateEvery(EndOfStage),
        update_constrain_state::UpdateSignalHandler = UpdateEvery(EndOfStep),
    )
        # Normalize T_exp!/T_lim! into fused T_exp_T_lim!
        if !isnothing(T_exp_T_lim!)
            @assert isnothing(T_exp!) "`T_exp_T_lim!` was passed, `T_exp!` must be `nothing`"
            @assert isnothing(T_lim!) "`T_exp_T_lim!` was passed, `T_lim!` must be `nothing`"
            _has_lim = true
            _has_exp = true
        elseif !isnothing(T_exp!) && !isnothing(T_lim!)
            # Wrap separate T_exp! + T_lim! into fused form
            T_exp_T_lim! = (du_exp, du_lim, u, p, t) -> begin
                T_exp!(du_exp, u, p, t)
                T_lim!(du_lim, u, p, t)
            end
            _has_lim = true
            _has_exp = true
        elseif !isnothing(T_exp!)
            # Explicit-only: wrap T_exp! into fused form, T_lim output unused
            T_exp_T_lim! = (du_exp, _du_lim, u, p, t) -> T_exp!(du_exp, u, p, t)
            _has_lim = false
            _has_exp = true
        elseif !isnothing(T_lim!)
            # Limiter-only: wrap T_lim! into fused form. There is no explicit
            # tendency (the T_exp output is never written), so _has_exp = false.
            T_exp_T_lim! = (_du_exp, du_lim, u, p, t) -> T_lim!(du_lim, u, p, t)
            _has_lim = true
            _has_exp = false
        else
            _has_lim = false
            _has_exp = false
        end
        _has_exp_lim = !isnothing(T_exp_T_lim!)
        _has_imp = !isnothing(T_imp!)
        _has_post_imp = !isnothing(T_post_imp!)
        args = (
            T_exp_T_lim!,
            T_imp!,
            T_post_imp!,
            lim!,
            dss!,
            constrain_state!,
            initialize_imp!,
            cache!,
            cache_imp!,
            initialize!,
            update_cache,
            update_constrain_state,
        )
        return new{
            typeof.(args)..., _has_lim, _has_exp, _has_exp_lim, _has_imp, _has_post_imp,
        }(
            args...,
        )
    end
end

"""Return `true` when the ODE function has an explicit tendency."""
has_T_exp(f) = !isnothing(f.T_exp_T_lim!)
has_T_exp(
    ::ClimaODEFunction{
        <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
        <:Any,
        HasExp,
    },
) where {HasExp} = HasExp

"""Return `true` when the ODE function uses the limiter path."""
has_T_lim(f) = false
has_T_lim(
    ::ClimaODEFunction{
        <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
        HasLim,
    },
) where {HasLim} = HasLim

"""Return `true` when the ODE function has a fused explicit/limiter tendency."""
has_T_exp_T_lim(f) = !isnothing(f.T_exp_T_lim!)
has_T_exp_T_lim(
    ::ClimaODEFunction{
        <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
        <:Any,
        <:Any, HasExpLim,
    },
) where {HasExpLim} = HasExpLim

"""Return `true` when the ODE function has an implicit tendency."""
has_T_imp(f) = !isnothing(f.T_imp!)
has_T_imp(
    ::ClimaODEFunction{
        <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
        <:Any,
        <:Any, <:Any, HasImp,
    },
) where {HasImp} = HasImp

"""Return `true` when the ODE function has a post-Newton correction tendency."""
has_T_post_imp(f) = !isnothing(f.T_post_imp!)
has_T_post_imp(
    ::ClimaODEFunction{
        <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
        <:Any,
        <:Any, <:Any, <:Any, HasPostImp,
    },
) where {HasPostImp} = HasPostImp

"""
    initialize_function!(f, u0, p, t0)

Call the parameter-cache initializer for `f` at the state `u0` that an integration starts from.

[`init`](@ref) calls it,
and so do the step-exchange methods of [`Multirate`](@ref) at the start of each sub-cycle.
It does nothing for a function without an `initialize!`.
"""
initialize_function!(f, u0, p, t0) = nothing
function initialize_function!(f::ClimaODEFunction, u0, p, t0)
    isnothing(f.initialize!) || f.initialize!(u0, p, t0)
    return nothing
end

"""
    StepFunction(step!; cache!, initialize!, update_cache)

State update that advances the state over a step, for use with [`DirectStep`](@ref).

`step!(u, p, t, dt)` advances `u` in place from `t` to `t + dt`.
The step `dt` is positive, and it is negative when the integration runs backward in time.
A `StepFunction` is typically an operator of an [`OperatorSplitFunction`](@ref),
where it represents a process with a solver of its own, such as a column physics update.

# Keyword Arguments
- `cache!(u, p, t)`: update of the parts of the parameter cache `p` that `step!` reads.
  It runs before a step that starts from a state written by another operator,
  and after each step according to `update_cache`.
  By default, `Returns(nothing)`.
- `initialize!(u, p, t)`: update of the parameter cache at the state that an integration
  starts from.
  By default, `cache!`.
- `update_cache`: policy for the `cache!` call after each step.
  By default, `UpdateEvery(EndOfStep)`.

# Examples
```julia
import ClimaTimeSteppers as CTS

decay!(u, p, t, dt) = (u .*= exp(-dt))
f = CTS.StepFunction(decay!)
```
"""
struct StepFunction{S, C, I, UC}
    step!::S
    cache!::C
    initialize!::I
    update_cache::UC
end
StepFunction(
    step!;
    cache! = Returns(nothing),
    initialize! = cache!,
    update_cache::UpdateSignalHandler = UpdateEvery(EndOfStep),
) = StepFunction(step!, cache!, initialize!, update_cache)

function initialize_function!(f::StepFunction, u0, p, t0)
    f.initialize!(u0, p, t0)
    return nothing
end

"""
    OperatorSplitFunction(fs; dss!, constrain_state!, cache!, update_cache, update_constrain_state)

Operators that advance the state one after another.

The splitting method, [`LieTrotterGodunov`](@ref) or [`StrangMarchuk`](@ref),
sets the order and the intervals of the operators.

Each element of the tuple `fs` is paired by position with an element of the tuple of algorithms
of the splitting method.
An element may be a [`ClimaODEFunction`](@ref), a [`StepFunction`](@ref),
a [`SplitFunction`](@ref) for [`Multirate`](@ref), or another `OperatorSplitFunction`.
The keyword arguments are the hooks that run once at the end of each full step,
after the last operator.

# Keyword Arguments
- `dss!(u, p, t)`: direct stiffness summation of the state.
  By default, `Returns(nothing)`.
- `constrain_state!(u, p, t)`: physical constraints on the state.
  By default, `Returns(nothing)`.
- `cache!(u, p, t)`: update of the parameter cache at the end of each step.
  It must leave the cache consistent for the first operator of the next step.
  By default, `nothing`, which selects the cache update of the first operator.
  A first operator that is a `SplitFunction` has no cache update,
  so the callbacks then need a `cache!` of the split.
- `update_cache`: policy for `cache!`.
  By default, `UpdateEvery(EndOfStep)`.
- `update_constrain_state`: policy for `constrain_state!`.
  By default, `UpdateEvery(EndOfStep)`.

# Examples
```julia
import ClimaTimeSteppers as CTS

f_physics = CTS.StepFunction(physics_step!)
f = CTS.OperatorSplitFunction((f_dynamics, f_physics); cache!)
```
"""
struct OperatorSplitFunction{FS <: Tuple, D, CS, C, UC, UCS}
    fs::FS
    dss!::D
    constrain_state!::CS
    cache!::C
    update_cache::UC
    update_constrain_state::UCS
end
function OperatorSplitFunction(
    fs::Tuple;
    dss! = Returns(nothing),
    constrain_state! = Returns(nothing),
    cache! = nothing,
    update_cache::UpdateSignalHandler = UpdateEvery(EndOfStep),
    update_constrain_state::UpdateSignalHandler = UpdateEvery(EndOfStep),
)
    isempty(fs) &&
        throw(ArgumentError("An `OperatorSplitFunction` needs at least one operator"))
    return OperatorSplitFunction(
        fs, dss!, constrain_state!, cache!, update_cache, update_constrain_state,
    )
end

function initialize_function!(f::SplitFunction, u0, p, t0)
    initialize_function!(f.f2, u0, p, t0)
    initialize_function!(f.f1, u0, p, t0)
    return nothing
end

function initialize_function!(f::OperatorSplitFunction, u0, p, t0)
    foreach(fi -> initialize_function!(fi, u0, p, t0), f.fs)
    return nothing
end

"""
    refresh_hook(f)

Return the cache update that makes the parameter cache consistent before a step of `f`.

The result is `nothing` when the algorithm of `f` updates the cache itself.
For an [`OperatorSplitFunction`](@ref) without a `cache!`, the result is the cache update of its
first operator.
"""
refresh_hook(f) = nothing
refresh_hook(f::ClimaODEFunction) = f.cache!
refresh_hook(f::StepFunction) = f.cache!
refresh_hook(f::OperatorSplitFunction) =
    isnothing(f.cache!) ? refresh_hook(first(f.fs)) : f.cache!

"""
    ForwardEulerODEFunction(f; jac_prototype, Wfact, tgrad)

ODE function that computes a forward Euler step of the state.

It is called as `f(un, u, p, t, dt)` and computes `un .= u .+ dt * tendency(u, p, t)`.

# Arguments
- `f`: callable with signature `f(un, u, p, t, dt)`

# Keyword Arguments
- `jac_prototype`: prototype matrix for the Jacobian
- `Wfact`: function `Wfact(W, u, p, dtγ, t)` computing ``W = dt\\gamma\\, J - I``.
- `tgrad`: function `tgrad(∂f∂t, u, p, t)` for the explicit time derivative.
"""
struct ForwardEulerODEFunction{F, J, W, T}
    f::F
    jac_prototype::J
    Wfact::W
    tgrad::T
end
ForwardEulerODEFunction(f; jac_prototype = nothing, Wfact = nothing, tgrad = nothing) =
    ForwardEulerODEFunction(f, jac_prototype, Wfact, tgrad)
(f::ForwardEulerODEFunction{F})(un, u, p, t, dt) where {F} = f.f(un, u, p, t, dt)

"""
    OffsetODEFunction(f, α, β, γ, x)

Evaluate `f` at an offset time and add a constant forcing.

Multirate methods use this internal wrapper to compute

```math
f(u, p, \\alpha + \\beta t) + \\gamma \\cdot x
```

Supports 3-arg (out-of-place), 4-arg, 5-arg (`α`), and 6-arg (`α, β`)
in-place call forms.

# Fields
- `f`: the wrapped ODE function.
- `α`: time offset.
- `β`: time scaling factor.
- `γ`: forcing coefficient.
- `x`: forcing vector.

This is a `mutable struct`, so multirate outer solvers can update the scalar
coefficients (`α`, `β`, `γ`) in place between stages.
"""
mutable struct OffsetODEFunction{F, S, A}
    f::F
    α::S
    β::S
    γ::S
    x::A
end
function OffsetODEFunction(f, α, β, γ, x)
    α, β, γ = promote(α, β, γ)
    OffsetODEFunction{typeof(f), typeof(γ), typeof(x)}(f, α, β, γ, x)
end

function (o::OffsetODEFunction)(u, p, t)
    o.f(u, p, o.α + o.β * t) .+ o.γ .* o.x
end
function (o::OffsetODEFunction)(du, u, p, t)
    o.f(du, u, p, o.α + o.β * t)
    du .+= o.γ .* o.x
end
function (o::OffsetODEFunction)(du, u, p, t, α)
    o.f(du, u, p, o.α + o.β * t, α)
    du .+= α .* o.γ .* o.x
end
function (o::OffsetODEFunction)(du, u, p, t, α, β)
    o.f(du, u, p, o.α + o.β * t, α, β)
    du .+= α .* o.γ .* o.x
end
