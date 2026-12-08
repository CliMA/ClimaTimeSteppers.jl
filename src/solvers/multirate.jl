export Multirate


"""
    Multirate(fast, slow)

Multirate Runge-Kutta method that pairs a slow outer algorithm with a fast inner algorithm.

The problem must be a [`SplitODEProblem`](@ref),
where `f1` is the fast tendency and `f2` is the slow tendency.
Pass the inner step length as `fast_dt` to [`init`](@ref) or [`solve`](@ref).
The documentation page on multirate methods describes both families of outer methods.

For the stage-exchange methods, `f1` is an [`IncrementingODEFunction`](@ref).

For the step-exchange methods, `f2` is a `ClimaODEFunction` with explicit and limited
tendencies only.
`f1` is a `ClimaODEFunction` with an inner algorithm such as an `IMEXAlgorithm`,
or an [`OperatorSplitFunction`](@ref) with an operator splitting method as the inner algorithm.
In an `OperatorSplitFunction`, the single `ClimaODEFunction` operator receives the slow forcing.

# Arguments
- `fast`: inner algorithm, for example `LSRK54CarpenterKennedy()`.
- `slow`: outer algorithm, one of:
  - [`LowStorageRungeKutta2N`](@ref) (stage-exchange).
  - [`MultirateInfinitesimalStep`](@ref) (stage-exchange).
  - [`WickerSkamarockRungeKutta`](@ref) (stage-exchange).
  - [`ForwardEulerForcing`](@ref) (step-exchange).
  - [`HeunForcing`](@ref) (step-exchange).

# Examples
```julia
using ClimaTimeSteppers
import ClimaTimeSteppers as CTS

# Stage-exchange: slow tendency re-evaluated at every outer stage.
prob = CTS.SplitODEProblem(f_fast, f_slow, u0, tspan, p)
alg  = Multirate(LSRK54CarpenterKennedy(), MIS3C())
sol  = CTS.solve(prob, alg; dt = 0.1, fast_dt = 0.01)

# Step-exchange: `f_fast` and `f_slow` are `ClimaODEFunction`s, and the inner
# sub-cycle is implicit-explicit.
prob = CTS.SplitODEProblem(f_fast, f_slow, u0, tspan, p)
alg  = Multirate(IMEXAlgorithm(ARS343(), NewtonsMethod()), HeunForcing())
sol  = CTS.solve(prob, alg; dt = 0.1, fast_dt = 0.1 / 4)
```
"""
struct Multirate{F, S} <: TimeSteppingAlgorithm
    fast::F
    slow::S
end


"""
    MultirateCache{OC, II}

Pre-allocated workspace for a [`Multirate`](@ref) method.

# Fields
- `outercache`: cache for the slow (outer) algorithm `alg.slow`, advancing the
  slow tendency `f2`.
- `innerinteg`: a full sub-integrator for the fast (inner) algorithm `alg.fast`.
  It advances the fast tendency `f1`, wrapped in a function that adds the slow forcing,
  over the inner timestep `fast_dt`.
"""
struct MultirateCache{OC, II}
    outercache::OC
    innerinteg::II
end

"""
    cts_remake(prob::ODEProblem; f)

Remake an ODE problem with a new function `f`.
"""
function cts_remake(prob::ODEProblem; f)
    return ODEProblem(f, prob.u0, prob.tspan, prob.p)
end

function init_cache(
    prob::ODEProblem,
    alg::Multirate;
    dt,
    fast_dt,
    kwargs...,
)

    @assert prob.f isa SplitFunction

    # subproblems
    outerprob = cts_remake(prob; f = prob.f.f1)
    outercache = init_cache(outerprob, alg.slow)

    innerfun = init_inner(prob, outercache, dt)
    innerprob = cts_remake(prob; f = innerfun)
    # The inner integrator's substeps are never saved, so disable its saving
    # callback to keep `solve!(innerinteg)` allocation-free.
    innerinteg = init(innerprob, alg.fast; dt = fast_dt, save = false, kwargs...)
    return MultirateCache(outercache, innerinteg)
end


function step_u!(int, cache::MultirateCache)
    outercache = cache.outercache
    tab = outercache.tableau

    u = int.u
    p = int.p
    dt = int.dt
    t = int.t

    innerinteg = cache.innerinteg
    fast_dt = innerinteg.dt

    N = n_stages(outercache)
    for stage in 1:N

        update_inner!(innerinteg, outercache, int.sol.prob.f.f2, u, p, t, dt, stage)

        # solve inner problem
        #  dv/dτ .= B[s]/(C[s+1] - C[s]) .* du .+ f_fast(v,τ) τ ∈ [τ0,τ1]

        # TODO: make this more generic
        # there are 2 strategies we can use here:
        #  a. use same fast_dt for all slow stages
        #     - problems for ARK (e.g. requires expensive LU factorization)
        #  b. use different fast_dt, cache expensive ops

        solve!(innerinteg)
        innerinteg.dt = fast_dt # reset
    end
end
