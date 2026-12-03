#=
julia --project=test
using Revise; include("test/solvers/multirate_step_exchange.jl")
=#
module StepExchangeTests

using ClimaTimeSteppers, LinearAlgebra, Test
import ClimaTimeSteppers as CTS
import LinearAlgebra: mul!, norm

# Linear test problem with two time scales
#
# The exact solution is `exp((A_exp + A_imp + A_slow + A_slow_imp) t) Y0`.
# The four parts are:
# - `A_exp`: fast and explicit, evaluated in the sub-cycle;
# - `A_imp`: fast and implicit, solved by the Newton method of the inner step;
# - `A_slow`: slow and explicit, held in the frozen forcing;
# - `A_slow_imp`: slow and implicit, solved as a separate operator of a split,
#   and present only with `slow_imp = true`.
# `A_exp`, `A_imp` and `A_slow` are combinations of the identity `Id2` and the rotation
# generator `J2`, and commute.
# `A_slow_imp` does not commute with them,
# so splitting it from the sub-cycle has an error of the order of the method.
const J2 = [0.0 -1.0; 1.0 0.0]
const Id2 = [1.0 0.0; 0.0 1.0]
const A_exp = 2.0 .* J2
const A_imp = -1.0 .* Id2 .+ 1.0 .* J2
const A_slow = -0.3 .* Id2
const A_slow_imp = [-2.0 0.0; 0.0 -0.5]
const Y0 = [1.0, 0.5]

exact_solution(t; slow_imp = false) =
    exp((A_exp .+ A_imp .+ A_slow .+ (slow_imp ? A_slow_imp : 0 .* Id2)) .* t) * Y0

implicit_function(A) = CTS.ODEFunction(
    (du, u, p, t) -> mul!(du, A, u);
    jac_prototype = zeros(2, 2),
    Wfact = (W, u, p, dtγ, t) -> (W .= dtγ .* A .- Id2),
)

const inner_alg = CTS.IMEXAlgorithm(CTS.ARS343(), CTS.NewtonsMethod(; max_iters = 2))

# Build an integrator of the test problem with a step-exchange `Multirate` method.
#
# - `route_lim = true` puts the frozen forcing in the limited part `G_lim`,
#   which the inner `lim!` acts on, instead of in `G`.
# - `slow_imp = true` adds the implicit slow tendency `A_slow_imp`
#   as the first operator of an `OperatorSplitFunction`:
#   `LieTrotterGodunov` with `ForwardEulerForcing`, `StrangMarchuk` with `HeunForcing`.
# - `update!`, when it is not `nothing`, is a state update `update!(u, p, t, dt)`
#   after each inner step, as a `StepFunction` in a nested `LieTrotterGodunov`.
#   It reads the cache that the inner step leaves, so it has no `cache!` of its own.
# - `log`, when it is a vector, receives `(; hook, t, u)` with a copy of the state
#   for each call of:
#   - the explicit slow tendency (`:slow`);
#   - `cache!`, `cache_imp!`, `initialize!` and `dss!` of the fast function;
#   - `cache!` of the slow function (`:slow_cache`);
#   - `cache!` of the `OperatorSplitFunction` (`:root_cache`);
#   - `cache!` of the implicit slow operator (`:slow_implicit_cache`).
# - The returned counters count the calls of the explicit slow tendency and of `lim!`.
function step_exchange_integrator(
    forcing; dt, fast_dt, n_steps,
    route_lim = false, slow_imp = false, log = nothing, update! = nothing, direction = 1,
    constrain_state! = Returns(nothing), T_post_imp! = nothing,
)
    slow_count = Ref(0)
    lim_count = Ref(0)
    record(hook) = function (u, p, t)
        isnothing(log) || push!(log, (; hook, t, u = copy(u)))
        return nothing
    end

    fast! = function (du_exp, du_lim, u, p, t)
        mul!(du_exp, A_exp, u)
        du_lim .= 0.0
        return nothing
    end
    lim! = function (y, p, t, ref)
        lim_count[] += 1
        @. y = clamp(y, -1.0e3, 1.0e3)
        return nothing
    end
    cache_imp! = record(:cache_imp)
    f_fast = CTS.ClimaODEFunction(;
        T_exp_T_lim! = fast!, T_imp! = implicit_function(A_imp), T_post_imp!, lim!,
        constrain_state! = slow_imp ? Returns(nothing) : constrain_state!,
        cache! = record(:cache), cache_imp!, initialize! = record(:initialize),
        dss! = record(:dss), initialize_imp! = Returns(nothing),
    )
    slow! = function (G, G_lim, u, p, t)
        slow_count[] += 1
        record(:slow)(u, p, t)
        if route_lim
            mul!(G_lim, A_slow, u)
            G .= 0.0
        else
            mul!(G, A_slow, u)
            G_lim .= 0.0
        end
        return nothing
    end
    f_slow = CTS.ClimaODEFunction(; T_exp_T_lim! = slow!, cache! = record(:slow_cache))

    fast, fast_alg = if isnothing(update!)
        (f_fast, inner_alg)
    else
        step = CTS.StepFunction(update!)
        fast_split = CTS.OperatorSplitFunction((f_fast, step); cache! = record(:cache))
        (fast_split, LieTrotterGodunov((inner_alg, DirectStep())))
    end
    multirate = CTS.Multirate(fast_alg, forcing)
    split = CTS.SplitFunction(fast, f_slow)
    f, alg = if slow_imp
        T_imp! = implicit_function(A_slow_imp)
        implicit_cache! = record(:slow_implicit_cache)
        f_slow_implicit = CTS.ClimaODEFunction(; T_imp!, cache! = implicit_cache!)
        ops = (f_slow_implicit, split)
        root_cache! = record(:root_cache)
        root = CTS.OperatorSplitFunction(ops; constrain_state!, cache! = root_cache!)
        Split = forcing isa ForwardEulerForcing ? LieTrotterGodunov : StrangMarchuk
        (root, Split((inner_alg, multirate)))
    else
        (split, multirate)
    end

    prob = CTS.ODEProblem(f, copy(Y0), (0.0, direction * dt * n_steps), nothing)
    integ = CTS.init(prob, alg; dt, fast_dt)
    return (; integ, slow_count, lim_count)
end

function run_step_exchange(forcing; kwargs...)
    (; integ, slow_count, lim_count) = step_exchange_integrator(forcing; kwargs...)
    for _ in 1:kwargs[:n_steps]
        CTS.step!(integ)
    end
    return (; u = copy(integ.u), slow_count = slow_count[], lim_count = lim_count[])
end

# Least-squares slope of log(error) versus log(dt).
function convergence_slope(dts, errs)
    slope, _ = hcat(log10.(dts), ones(length(dts))) \ log10.(errs)
    return slope
end

@testset "step-exchange multirate" begin
    @testset "convergence order" begin
        n_steps = [8, 16, 32, 64]
        t_end = 1.0
        dts = t_end ./ n_steps
        for slow_imp in (false, true),
            (forcing, expected) in ((ForwardEulerForcing(), 1), (HeunForcing(), 2))

            errs = map(zip(dts, n_steps)) do (dt, ns)
                args = (; dt, fast_dt = dt / 8, n_steps = ns, slow_imp)
                res = run_step_exchange(forcing; args...)
                norm(res.u .- exact_solution(t_end; slow_imp))
            end
            @test abs(convergence_slope(dts, errs) - expected) < 0.2
        end
    end

    @testset "convergence order backward in time" begin
        n_steps = [8, 16, 32, 64]
        t_end = 1.0
        dts = t_end ./ n_steps
        for slow_imp in (false, true),
            (forcing, expected) in ((ForwardEulerForcing(), 1), (HeunForcing(), 2))

            errs = map(zip(dts, n_steps)) do (dt, ns)
                args = (; dt, fast_dt = dt / 8, n_steps = ns, slow_imp, direction = -1)
                res = run_step_exchange(forcing; args...)
                norm(res.u .- exact_solution(-t_end; slow_imp))
            end
            @test abs(convergence_slope(dts, errs) - expected) < 0.2
        end
    end

    @testset "implicit-only fast component" begin
        n_steps = [8, 16, 32, 64]
        dts = 1.0 ./ n_steps
        f_fast = CTS.ClimaODEFunction(; T_imp! = implicit_function(A_imp))
        f_slow =
            CTS.ClimaODEFunction(; T_exp! = (du, u, p, t) -> mul!(du, A_exp .+ A_slow, u))
        for (forcing, expected) in ((ForwardEulerForcing(), 1), (HeunForcing(), 2))
            alg = CTS.Multirate(inner_alg, forcing)
            errs = map(zip(dts, n_steps)) do (dt, ns)
                prob = CTS.SplitODEProblem(f_fast, f_slow, copy(Y0), (0.0, 1.0), nothing)
                integ = CTS.init(prob, alg; dt, fast_dt = dt / 8)
                CTS.solve!(integ)
                norm(integ.u .- exact_solution(1.0))
            end
            @test abs(convergence_slope(dts, errs) - expected) < 0.2
        end
    end

    @testset "explicit and limited tendencies in any combination" begin
        # Each component has either an unlimited or a limited tendency,
        # and every combination gives the same solution.
        fast(kind) = CTS.ClimaODEFunction(; kind => (du, u, p, t) -> mul!(du, A_exp, u))
        slow(kind) = CTS.ClimaODEFunction(; kind => (du, u, p, t) -> mul!(du, A_slow, u))
        exact = exp((A_exp .+ A_slow) .* 1.0) * Y0
        kinds = (:T_exp!, :T_lim!)
        for forcing in (ForwardEulerForcing(), HeunForcing())
            alg = CTS.Multirate(CTS.ExplicitAlgorithm(CTS.SSP33ShuOsher()), forcing)
            results = map(Iterators.product(kinds, kinds)) do (fast_kind, slow_kind)
                f1, f2 = fast(fast_kind), slow(slow_kind)
                prob = CTS.SplitODEProblem(f1, f2, copy(Y0), (0.0, 1.0), nothing)
                integ = CTS.init(prob, alg; dt = 0.05, fast_dt = 0.05 / 4)
                CTS.solve!(integ)
                integ.u
            end
            @test all(u -> u ≈ results[1], results)
            @test norm(results[1] .- exact) < 2.0e-2
        end
    end

    @testset "large Float32 time" begin
        # The final inner step is shortened to end at the step end, also at times whose
        # resolution in Float32 is coarser than the remainder of the step.
        sizes = Float32[]
        record! = (u, p, t, h) -> (push!(sizes, h); nothing)
        zero_tendency = CTS.ClimaODEFunction(; T_exp! = (du, u, p, t) -> (du .= 0.0f0))
        f_fast = CTS.OperatorSplitFunction((zero_tendency, CTS.StepFunction(record!)))
        t0 = 1.0f6
        tspan = (t0, t0 + 60.0f0)
        prob = CTS.SplitODEProblem(f_fast, zero_tendency, Float32[1.0], tspan, nothing)
        inner = LieTrotterGodunov((CTS.ExplicitAlgorithm(CTS.RK4()), DirectStep()))
        alg = CTS.Multirate(inner, ForwardEulerForcing())
        integ = CTS.init(prob, alg; dt = 30.0f0, fast_dt = 7.0f0)
        CTS.solve!(integ)
        @test sizes == repeat(Float32[7, 7, 7, 7, 2], 2)
        @test integ.t == t0 + 60.0f0
    end

    @testset "slow-function call count" begin
        n_steps = 5
        for (forcing, per_step) in ((ForwardEulerForcing(), 1), (HeunForcing(), 2))
            res = run_step_exchange(forcing; dt = 0.1, fast_dt = 0.1 / 4, n_steps)
            @test res.slow_count == per_step * n_steps
        end
    end

    @testset "limited-forcing path" begin
        args = (; dt = 0.025, fast_dt = 0.025 / 4, n_steps = 20)
        for forcing in (ForwardEulerForcing(), HeunForcing())
            base = run_step_exchange(forcing; route_lim = false, args...)
            limited = run_step_exchange(forcing; route_lim = true, args...)
            @test limited.lim_count > 0
            # Putting the forcing in the limited part gives the same solution.
            @test limited.u ≈ base.u rtol = 1.0e-10
            @test norm(limited.u .- exact_solution(args.dt * args.n_steps)) < 5.0e-3
        end
    end

    @testset "component checks" begin
        f_fast = CTS.ClimaODEFunction(; T_exp! = (du, u, p, t) -> mul!(du, A_exp, u))
        slow!(G, G_lim, u, p, t) = mul!(G, A_slow, u)
        noop(args...) = nothing
        slow_with(; kwargs...) = CTS.ClimaODEFunction(; T_exp! = slow!, kwargs...)
        multirate(fast_alg) = CTS.Multirate(fast_alg, ForwardEulerForcing())
        function init_with(f1, f2; alg = multirate(inner_alg))
            prob = CTS.SplitODEProblem(f1, f2, copy(Y0), (0.0, 1.0), nothing)
            return CTS.init(prob, alg; dt = 0.1, fast_dt = 0.025)
        end
        # The slow component is a `ClimaODEFunction` with explicit tendencies only.
        @test_throws ArgumentError init_with(f_fast, slow!)
        T_imp! = implicit_function(A_slow_imp)
        @test_throws ArgumentError init_with(f_fast, slow_with(; T_imp!))
        @test_throws ArgumentError init_with(f_fast, slow_with(; lim! = noop))
        @test_throws ArgumentError init_with(f_fast, slow_with(; constrain_state! = noop))
        # The `ClimaODEFunction` operator of a fast split has no `constrain_state!`.
        constrained = CTS.ClimaODEFunction(;
            T_exp! = (du, u, p, t) -> mul!(du, A_exp, u),
            constrain_state! = noop,
        )
        constrained_split = CTS.OperatorSplitFunction((constrained, CTS.StepFunction(noop)))
        lie_alg = multirate(LieTrotterGodunov((inner_alg, DirectStep())))
        @test_throws ArgumentError init_with(constrained_split, slow_with(); alg = lie_alg)
        # A fast split has exactly one `ClimaODEFunction` operator.
        two = CTS.OperatorSplitFunction((f_fast, f_fast))
        two_alg = multirate(LieTrotterGodunov((inner_alg, inner_alg)))
        @test_throws ArgumentError init_with(two, slow_with(); alg = two_alg)
    end

    @testset "Heun cache updates" begin
        dt = 0.1
        fast_dt = dt / 4
        log = []
        (; integ) = step_exchange_integrator(HeunForcing(); log, dt, fast_dt, n_steps = 1)
        # At `init`, the inner integrator updates its cache, and then the `initialize!` of
        # the slow function and of the fast function run, in that order.
        @test [e.hook for e in log] == [:cache_imp, :slow_cache, :initialize]
        empty!(log)
        CTS.step!(integ)
        # The `dss!` of the fast function runs inside the sub-cycles.
        @test any(e -> e.hook == :dss && 0 < e.t < dt, log)
        slows = findall(e -> e.hook == :slow, log)
        @test length(slows) == 2
        @test log[slows[1]].t == 0.0
        @test log[slows[1]].u == Y0
        @test log[slows[2]].t == dt
        # The `cache!` of the slow function runs before each slow evaluation,
        # at the same state and time.
        for i in slows
            @test log[i - 1].hook == :slow_cache
            @test log[i - 1].t == log[i].t
            @test log[i - 1].u == log[i].u
        end
        # `initialize!` of the fast function runs at the start of each sub-cycle,
        # at the step start state and time, after the slow evaluation.
        starts = findall(e -> e.hook == :initialize, log)
        @test length(starts) == 2
        @test all(i -> log[i].t == 0.0 && log[i].u == Y0, starts)
        @test slows[1] < starts[1] < slows[2] < starts[2]
        # `cache!` of the fast function runs once, at the step end state and time.
        full = findall(e -> e.hook == :cache, log)
        @test length(full) == 1
        @test log[only(full)].t == dt
        @test log[only(full)].u == integ.u
        @test only(full) == length(log)
    end

    @testset "implicit slow operator" begin
        dt = 0.1
        args = (; dt, fast_dt = dt / 4, n_steps = 2, slow_imp = true)
        for (forcing, halves) in ((ForwardEulerForcing(), false), (HeunForcing(), true))
            log = []
            (; integ) = step_exchange_integrator(forcing; log, args...)
            for n in 1:2
                n_log = length(log)
                CTS.step!(integ)
                step_log = log[(n_log + 1):end]
                hooks = [e.hook for e in step_log]
                first_slow = findfirst(==(:slow), hooks)
                slow_implicit = findall(==(:slow_implicit_cache), hooks)
                # The implicit slow operator comes first,
                # and it ends with its own `cache!`.
                # Strang splitting solves it again after the sub-cycles,
                # starting at the midpoint time.
                @test !isempty(slow_implicit) && first(slow_implicit) < first_slow
                @test any(>(first_slow), slow_implicit) == halves
                # The `cache!` of the `OperatorSplitFunction` runs once, last.
                @test count(==(:root_cache), hooks) == 1
                @test last(hooks) == :root_cache
                @test step_log[end].t ≈ n * dt
                # The nested `Multirate` runs the end-of-step `cache!` of its fast
                # function once.
                @test count(==(:cache), hooks) == 1
            end
        end
    end

    @testset "T_post_imp! threading" begin
        for forcing in (ForwardEulerForcing(), HeunForcing())
            post_count = Ref(0)
            post_imp! = function (du, u, p, t)
                post_count[] += 1
                du .= 0.0
                return nothing
            end
            kwargs = (; dt = 0.1, fast_dt = 0.1 / 4, n_steps = 2)
            res = run_step_exchange(forcing; T_post_imp! = post_imp!, kwargs...)
            # `T_post_imp!` runs inside the sub-cycle,
            # and a zero correction leaves the solution unchanged.
            @test post_count[] > 0
            @test res.u == run_step_exchange(forcing; kwargs...).u
        end
    end

    @testset "state update after each inner step" begin
        dt = 0.5
        n_sub = 4
        fast_dt = dt / n_sub
        n_steps = 3
        shift = [0.01, -0.03]
        args = (; dt, fast_dt, n_steps)
        for (forcing, cycles_per_step) in ((ForwardEulerForcing(), 1), (HeunForcing(), 2))
            n_updates = cycles_per_step * n_sub * n_steps

            # An update that does nothing leaves the solution unchanged.
            ref = step_exchange_integrator(forcing; args...)
            inert = step_exchange_integrator(forcing; args..., update! = Returns(nothing))
            for _ in 1:n_steps
                CTS.step!(ref.integ)
                CTS.step!(inert.integ)
            end
            @test inert.integ.u == ref.integ.u

            # An update that changes the state runs once per inner step of each sub-cycle,
            # over that inner step.
            # The `cache_imp!` at the end of the inner step serves the update,
            # and the end-of-step `cache_imp!` of the fast split runs at the updated state.
            log = []
            update! = function (u, p, t, h)
                push!(log, (; hook = :update, t, u = copy(u), h))
                @. u += shift * h
                return nothing
            end
            (; integ) = step_exchange_integrator(forcing; log, args..., update!)
            for _ in 1:n_steps
                CTS.step!(integ)
            end
            fires = findall(e -> e.hook == :update, log)
            @test length(fires) == n_updates
            @test all(i -> log[i].h == fast_dt, fires)
            @test [log[i].t for i in fires] == [
                (s - 1) * dt + (k - 1) * fast_dt for s in 1:n_steps for
                _ in 1:cycles_per_step for k in 1:n_sub
            ]
            for i in fires
                @test log[i - 1].hook == :cache_imp
                @test log[i - 1].u == log[i].u
                @test log[i + 1].hook == :cache_imp
                @test log[i + 1].t == log[i].t + fast_dt
                @test log[i + 1].u == log[i].u .+ shift .* fast_dt
            end
            @test integ.u != ref.integ.u
        end
    end

    @testset "state update with a shortened final inner step" begin
        # With a fast step of 3/16 in a step of 1/2, the final inner step is 1/8.
        dt = 0.5
        fast_dt = 0.1875
        for (forcing, cycles_per_step) in ((ForwardEulerForcing(), 1), (HeunForcing(), 2))
            sizes = Float64[]
            times = Float64[]
            update! = function (u, p, t, h)
                push!(times, t)
                push!(sizes, h)
                return nothing
            end
            (; integ) = step_exchange_integrator(forcing; dt, fast_dt, n_steps = 1, update!)
            CTS.step!(integ)
            @test sizes == repeat([fast_dt, fast_dt, 0.125], cycles_per_step)
            @test times == repeat([0.0, 0.1875, 0.375], cycles_per_step)
        end
    end

    @testset "initialize! at each sub-cycle start" begin
        dt = 0.5
        fast_dt = dt / 4
        n_steps = 3
        for (forcing, cycles_per_step) in ((ForwardEulerForcing(), 1), (HeunForcing(), 2))
            log = []
            (; integ) = step_exchange_integrator(forcing; log, dt, fast_dt, n_steps)
            empty!(log)
            u_starts = map(1:n_steps) do _
                u_start = copy(integ.u)
                CTS.step!(integ)
                return u_start
            end
            starts = findall(e -> e.hook == :initialize, log)
            @test length(starts) == cycles_per_step * n_steps
            # Every sub-cycle starts from the step start state.
            @test [log[i].t for i in starts] ==
                  [(s - 1) * dt for s in 1:n_steps for _ in 1:cycles_per_step]
            @test [log[i].u for i in starts] ==
                  [u_starts[s] for s in 1:n_steps for _ in 1:cycles_per_step]
            # It runs after the slow evaluation, before the first inner step.
            @test all(i -> log[i - 1].hook == :slow, starts)
        end
    end

    @testset "constrain_state! threading" begin
        n_steps = 5
        args = (; dt = 0.1, fast_dt = 0.1 / 4, n_steps)
        for slow_imp in (false, true), forcing in (ForwardEulerForcing(), HeunForcing())
            constrain_count = Ref(0)
            constrain_state! = function (u, p, t)
                constrain_count[] += 1
                u[2] = 0.0
                return nothing
            end
            res = run_step_exchange(forcing; args..., slow_imp, constrain_state!)
            # `constrain_state!` runs once per step, on the end state,
            # from the fast function or from the `OperatorSplitFunction`.
            @test constrain_count[] == n_steps
            @test res.u[2] == 0.0
        end
    end
end

end
