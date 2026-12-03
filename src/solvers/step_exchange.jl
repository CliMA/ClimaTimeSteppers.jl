export ForwardEulerForcing, HeunForcing

#####
##### Step-exchange multirate outer methods. See
##### docs/src/algorithm_formulations/mrrk.md ("Step-exchange (split-explicit) methods").
#####

"""
    StepExchangeForcing

Supertype of the step-exchange outer methods, which are passed as `slow` to [`Multirate`](@ref).

A step-exchange method evaluates the slow tendency only at whole-step states.
It holds the result fixed, as the frozen slow forcing, while the fast system sub-cycles over
the whole step.
The subtype sets how the frozen forcing is formed.

Subtypes:
- [`ForwardEulerForcing`](@ref): first order, one slow evaluation per step.
- [`HeunForcing`](@ref): second order, two slow evaluations per step.
"""
abstract type StepExchangeForcing <: TimeSteppingAlgorithm end

"""
    ForwardEulerForcing()

First-order step-exchange outer method for [`Multirate`](@ref).

Each step evaluates the slow tendency at the step start state,
and sub-cycles the fast system over the whole step with that forcing held fixed.
Without a fast tendency, the method is the forward Euler method.

# Examples
```julia
alg = Multirate(IMEXAlgorithm(ARS343(), NewtonsMethod()), ForwardEulerForcing())
```

See also [`HeunForcing`](@ref).
"""
struct ForwardEulerForcing <: StepExchangeForcing end

"""
    HeunForcing()

Second-order step-exchange outer method for [`Multirate`](@ref).

Each step evaluates the slow tendency at the step start state,
sub-cycles to a predicted end state, and evaluates the slow tendency again there.
It then sub-cycles again from the step start state with the average of the two evaluations.
Without a fast tendency, the method is Heun's method.

# Examples
```julia
alg = Multirate(IMEXAlgorithm(ARS343(), NewtonsMethod()), HeunForcing())
```

See also [`ForwardEulerForcing`](@ref).
"""
struct HeunForcing <: StepExchangeForcing end

"""
    DualOffsetODEFunction{WE, WL}(f, G, G_lim)

Fused explicit and limited tendency `f` with a frozen forcing pair added to its outputs.

Calling it as `o(du_exp, du_lim, u, p, t)` evaluates `f(du_exp, du_lim, u, p, t)`,
then adds `G` to `du_exp` and `G_lim` to `du_lim`,
so the inner limiter acts on the limited forcing.
`WE` and `WL` state whether `f` writes `du_exp` and `du_lim`.
An output that `f` does not write is set to the forcing instead.
`G` and `G_lim` are held by reference,
and the outer step updates them in place between sub-cycles.
"""
struct DualOffsetODEFunction{WE, WL, F, A}
    f::F
    G::A
    G_lim::A
end
DualOffsetODEFunction{WE, WL}(f::F, G::A, G_lim::A) where {WE, WL, F, A} =
    DualOffsetODEFunction{WE, WL, F, A}(f, G, G_lim)
function (o::DualOffsetODEFunction{WE, WL})(du_exp, du_lim, u, p, t) where {WE, WL}
    (WE || WL) && o.f(du_exp, du_lim, u, p, t)
    WE ? (du_exp .+= o.G) : (du_exp .= o.G)
    WL ? (du_lim .+= o.G_lim) : (du_lim .= o.G_lim)
    return nothing
end

"""
    OffsetExplicitFunction{WE}(f, G)

Explicit tendency `f` with a frozen forcing `G` added to its output.

Calling it as `o(du, u, p, t)` evaluates `f(du, nothing, u, p, t)` and adds `G` to `du`.
`WE` states whether `f` writes `du`; if it does not, `du` is set to `G`.
"""
struct OffsetExplicitFunction{WE, F, A}
    f::F
    G::A
end
OffsetExplicitFunction{WE}(f::F, G::A) where {WE, F, A} =
    OffsetExplicitFunction{WE, F, A}(f, G)
function (o::OffsetExplicitFunction{WE})(du, u, p, t) where {WE}
    if WE
        o.f(du, nothing, u, p, t)
        du .+= o.G
    else
        du .= o.G
    end
    return nothing
end

"""
    StepExchangeCache{O, FS, FF, B, B2, DT}

Workspace of a step-exchange [`Multirate`](@ref) method.

# Fields
- `forcing`: the [`StepExchangeForcing`](@ref) method.
- `slow_fn`: the slow `ClimaODEFunction`.
  Its `cache!` runs before each evaluation of its explicit and limited tendencies.
- `fast_fn`: the fast function, a `ClimaODEFunction` or an `OperatorSplitFunction`.
  Its `initialize!` runs at the start of each sub-cycle,
  and its `constrain_state!` and `cache!` at the end of each step.
- `G`, `G_lim`: frozen slow forcing pair, which the inner sub-cycle adds to its tendencies.
- `G2`, `G2_lim`: frozen slow forcing pair at the predicted end state of `HeunForcing`,
  or `nothing`.
- `U0`: step start state of `HeunForcing`, or `nothing`.
- `fast_dt`: length of an inner step.
"""
struct StepExchangeCache{O <: StepExchangeForcing, FS, FF, B, B2, DT}
    forcing::O
    slow_fn::FS
    fast_fn::FF
    G::B
    G_lim::B
    G2::B2
    G2_lim::B2
    U0::B2
    fast_dt::DT
end

"""
    second_pass_buffers(forcing, u0)

Allocate the buffers `(G2, G2_lim, U0)` that the second sub-cycle of `forcing` needs.

`HeunForcing` gets three arrays shaped like `u0`.
`ForwardEulerForcing`, which has no second sub-cycle, gets `(nothing, nothing, nothing)`.
"""
second_pass_buffers(::ForwardEulerForcing, u0) = (nothing, nothing, nothing)
second_pass_buffers(::HeunForcing, u0) = (zero(u0), zero(u0), zero(u0))

"""
    check_slow_function(f)

Throw an `ArgumentError` unless `f` can be the slow component of a step-exchange method.

The slow component is a `ClimaODEFunction` with neither an implicit tendency
nor a `lim!` or `constrain_state!`.
"""
function check_slow_function(f)
    f isa ClimaODEFunction || throw(
        ArgumentError(
            "The slow component of a step-exchange method must be a `ClimaODEFunction`",
        ),
    )
    (has_T_imp(f) || has_T_post_imp(f)) && throw(
        ArgumentError(
            "The slow component of a step-exchange method has an implicit tendency. Solve it \
             as a separate operator of an `OperatorSplitFunction`, for example with \
             `StrangMarchuk`",
        ),
    )
    (f.lim! isa Returns && f.constrain_state! isa Returns) || throw(
        ArgumentError(
            "The slow component of a step-exchange method has a `lim!` or a \
             `constrain_state!`, which the method does not call. The `lim!` of the fast \
             component acts on the limited forcing, and the `constrain_state!` of the fast \
             component runs at the end of each step",
        ),
    )
    return nothing
end

"""
    forced_function(f, G, G_lim, slow_has_lim)

Return the function that the inner sub-cycle advances.

The result is the fast function `f` with the frozen forcing pair `G`, `G_lim` added to its
explicit and limited tendencies.
The result has a limited tendency only if `f` has one or `slow_has_lim` is `true`.
For a `ClimaODEFunction`, the result uses `cache_imp!` of `f` as both of its cache updates,
and it has no `constrain_state!`.
For an `OperatorSplitFunction`, the forcing is added to its only `ClimaODEFunction` operator,
the other operators are unchanged, and the result keeps only the `dss!` of `f`.
"""
function forced_function(f::ClimaODEFunction, G, G_lim, slow_has_lim)
    hooks = (;
        T_imp! = f.T_imp!, T_post_imp! = f.T_post_imp!,
        cache! = f.cache_imp!, cache_imp! = f.cache_imp!,
        lim! = f.lim!, dss! = f.dss!, initialize_imp! = f.initialize_imp!,
    )
    if has_T_lim(f) || slow_has_lim
        forced = DualOffsetODEFunction{has_T_exp(f), has_T_lim(f)}(f.T_exp_T_lim!, G, G_lim)
        return ClimaODEFunction(; T_exp_T_lim! = forced, hooks...)
    else
        forced = OffsetExplicitFunction{has_T_exp(f)}(f.T_exp_T_lim!, G)
        return ClimaODEFunction(; T_exp! = forced, hooks...)
    end
end
function forced_function(f::OperatorSplitFunction, G, G_lim, slow_has_lim)
    count(fi -> fi isa ClimaODEFunction, f.fs) == 1 || throw(
        ArgumentError(
            "The fast `OperatorSplitFunction` of a step-exchange method must have exactly \
             one `ClimaODEFunction` operator, which receives the frozen forcing",
        ),
    )
    for fi in f.fs
        fi isa ClimaODEFunction && !(fi.constrain_state! isa Returns) &&
            throw(
                ArgumentError(
                    "The `ClimaODEFunction` operator of a fast `OperatorSplitFunction` has a \
                 `constrain_state!`, which the step-exchange method does not call. Pass it \
                 to the fast `OperatorSplitFunction` instead, which runs it at the end of \
                 each step",
                ),
            )
    end
    fs = map(f.fs) do fi
        fi isa ClimaODEFunction ? forced_function(fi, G, G_lim, slow_has_lim) : fi
    end
    return OperatorSplitFunction(fs; f.dss!)
end
forced_function(f, G, G_lim, slow_has_lim) = throw(
    ArgumentError(
        "The fast component of a step-exchange method must be a `ClimaODEFunction` or an \
         `OperatorSplitFunction`, got a $(typeof(f))",
    ),
)

function init_cache(
    prob::ODEProblem, alg::Multirate{F, <:StepExchangeForcing}; dt, fast_dt, kwargs...,
) where {F}
    prob.f isa SplitFunction || throw(
        ArgumentError("The function of a `Multirate` method must be a `SplitFunction`"),
    )
    (; f1, f2) = prob.f
    check_slow_function(f2)
    u0 = prob.u0
    G = zero(u0)
    G_lim = zero(u0)
    G2, G2_lim, U0 = second_pass_buffers(alg.slow, u0)
    innerprob = cts_remake(prob; f = forced_function(f1, G, G_lim, has_T_lim(f2)))
    # The inner steps end at the times of the outer step.
    fast_dt = first(promote(fast_dt, dt))
    innerinteg = init(innerprob, alg.fast; dt = fast_dt, save = false, kwargs...)
    outercache = StepExchangeCache(alg.slow, f2, f1, G, G_lim, G2, G2_lim, U0, fast_dt)
    return MultirateCache(outercache, innerinteg)
end

"""
    slow_forcing!(G, G_lim, slow_fn, u, p, t)

Evaluate the explicit and limited slow tendencies at `u` into the frozen slow forcing pair.

`slow_fn.cache!` runs at `u` first, and the results go into `G` and `G_lim`.
"""
function slow_forcing!(G, G_lim, slow_fn, u, p, t)
    slow_fn.cache!(u, p, t)
    has_T_exp_T_lim(slow_fn) && slow_fn.T_exp_T_lim!(G, G_lim, u, p, t)
    return nothing
end

"""
    inner_step_count(dt, fast_dt)

Return the number of inner steps of length at most `fast_dt` that cover a step `dt`.

A ratio within a relative tolerance of `sqrt(eps)` of an integer counts as that integer,
so that rounding does not add a vanishing final step.
"""
function inner_step_count(dt, fast_dt)
    ratio = abs(float(dt / fast_dt))
    n = round(Int, ratio)
    return max(
        1,
        isapprox(ratio, n; rtol = sqrt(eps(typeof(ratio)))) ? n : ceil(Int, ratio),
    )
end

"""
    subcycle!(inner, fast_fn, u_start, p, t, dt, fast_dt)

Advance the inner integrator from `u_start` over `[t, t + dt]`, and return its state.

`initialize_function!` of `fast_fn` runs at `u_start` first.
The inner integrator takes steps of length `fast_dt` in the direction of `dt`,
and the final step is shortened to end at `t + dt`.
"""
function subcycle!(inner, fast_fn, u_start, p, t, dt, fast_dt)
    initialize_function!(fast_fn, u_start, p, t)
    t_end = t + dt
    h = dt > zero(dt) ? fast_dt : -fast_dt
    n = inner_step_count(dt, fast_dt)
    inner.u .= u_start
    inner.t = t
    for k in 1:n
        inner.dt = k < n ? h : t_end - inner.t
        step_u!(inner, inner.cache)
        inner.t = k < n ? inner.t + h : t_end
    end
    return inner.u
end

"""
    finish_exchange_step!(fast_fn, u, p, t)

Run the end-of-step hooks of the fast function at the step result `u` and the end time `t`.
"""
function finish_exchange_step!(f::ClimaODEFunction, u, p, t)
    needs_update!(f.update_constrain_state, EndOfStepSignal()) &&
        f.constrain_state!(u, p, t)
    needs_update!(f.update_cache, EndOfStepSignal()) && f.cache!(u, p, t)
    return nothing
end
finish_exchange_step!(f::OperatorSplitFunction, u, p, t) = finish_split_step!(f, u, p, t)

function step_u!(integrator, cache::MultirateCache{<:StepExchangeCache})
    exchange_step!(integrator, cache, cache.outercache.forcing)
    return integrator.u
end

"""
    exchange_step!(integrator, cache, forcing)

Take one step of the step-exchange method `forcing`.

The end-of-step `constrain_state!` and `cache!` of the fast function run at the step result.
"""
function exchange_step!(integrator, cache, ::ForwardEulerForcing)
    (; outercache, innerinteg) = cache
    (; slow_fn, fast_fn, G, G_lim, fast_dt) = outercache
    (; u, p, t, dt) = integrator
    slow_forcing!(G, G_lim, slow_fn, u, p, t)
    subcycle!(innerinteg, fast_fn, u, p, t, dt, fast_dt)
    u .= innerinteg.u
    finish_exchange_step!(fast_fn, u, p, t + dt)
    return nothing
end

function exchange_step!(integrator, cache, ::HeunForcing)
    (; outercache, innerinteg) = cache
    (; slow_fn, fast_fn, G, G_lim, G2, G2_lim, U0, fast_dt) = outercache
    (; u, p, t, dt) = integrator
    U0 .= u
    slow_forcing!(G, G_lim, slow_fn, U0, p, t)
    subcycle!(innerinteg, fast_fn, U0, p, t, dt, fast_dt)
    slow_forcing!(G2, G2_lim, slow_fn, innerinteg.u, p, t + dt)
    @. G = (G + G2) / 2
    @. G_lim = (G_lim + G2_lim) / 2
    subcycle!(innerinteg, fast_fn, U0, p, t, dt, fast_dt)
    u .= innerinteg.u
    finish_exchange_step!(fast_fn, u, p, t + dt)
    return nothing
end
