#=
julia --project=test
using Revise; include("test/solvers/operator_splitting.jl")
=#
module OperatorSplittingTests

using ClimaTimeSteppers, LinearAlgebra, Test
using ClimaUtilities.TimeManager: ITime
using Dates: DateTime, Microsecond, Minute, Second
import ClimaTimeSteppers as CTS
import ClimaTimeSteppers: Callbacks
import LinearAlgebra: mul!, norm

# Three linear operators that do not commute.
# Each `StepFunction` advances its operator exactly,
# so the error of a split is the splitting error alone.
const A = [-1.0 2.0; 0.0 -0.5]
const B = [0.0 -1.0; 1.0 -0.2]
const C = [-0.4 0.0; 0.7 -0.1]
const Y0 = [1.0, 0.5]
const Id2 = [1.0 0.0; 0.0 1.0]
exact_step(M) = (u, p, t, dt) -> (u .= exp(M .* dt) * u)

implicit_function(M) = CTS.ODEFunction(
    (du, u, p, t) -> mul!(du, M, u);
    jac_prototype = zeros(2, 2),
    Wfact = (W, u, p, dtγ, t) -> (W .= dtγ .* M .- Id2),
)
const imex = CTS.IMEXAlgorithm(CTS.ARS343(), CTS.NewtonsMethod(; max_iters = 2))

function run_split(f, alg; dt, n_steps, p = nothing, t0 = 0.0, direction = 1)
    tspan = (t0, t0 + direction * dt * n_steps)
    integ = CTS.init(CTS.ODEProblem(f, copy(Y0), tspan, p), alg; dt)
    for _ in 1:n_steps
        CTS.step!(integ)
    end
    return integ
end

convergence_slope(dts, errs) = first(hcat(log10.(dts), ones(length(dts))) \ log10.(errs))

@testset "operator splitting" begin
    @testset "convergence order" begin
        t_end = 1.0
        n_steps = [8, 16, 32, 64]
        dts = t_end ./ n_steps
        exact = exp((A .+ B) .* t_end) * Y0
        exact_steps = map(CTS.StepFunction ∘ exact_step, (A, B))
        exact_operators = CTS.OperatorSplitFunction(exact_steps)
        implicit_a = CTS.ClimaODEFunction(; T_imp! = implicit_function(A))
        explicit_b = CTS.ClimaODEFunction(; T_exp! = (du, u, p, t) -> mul!(du, B, u))
        ode_operators = CTS.OperatorSplitFunction((implicit_a, explicit_b))
        explicit = CTS.ExplicitAlgorithm(CTS.RK4())
        rosenbrock = CTS.RosenbrockAlgorithm(CTS.tableau(CTS.SSPKnoth()))
        for (f, algs) in (
                (exact_operators, (DirectStep(), DirectStep())),
                (ode_operators, (imex, explicit)),
                (ode_operators, (rosenbrock, explicit)),
            ),
            (Split, expected) in ((LieTrotterGodunov, 1), (StrangMarchuk, 2))

            errs = map(zip(dts, n_steps)) do (dt, ns)
                norm(run_split(f, Split(algs); dt, n_steps = ns).u .- exact)
            end
            @test abs(convergence_slope(dts, errs) - expected) < 0.2
        end
    end

    @testset "convergence order with three operators" begin
        t_end = 1.0
        n_steps = [8, 16, 32, 64]
        dts = t_end ./ n_steps
        f = CTS.OperatorSplitFunction(map(CTS.StepFunction ∘ exact_step, (A, B, C)))
        algs = (DirectStep(), DirectStep(), DirectStep())
        for direction in (1, -1)
            exact = exp((A .+ B .+ C) .* (direction * t_end)) * Y0
            for (Split, expected) in ((LieTrotterGodunov, 1), (StrangMarchuk, 2))
                errs = map(zip(dts, n_steps)) do (dt, ns)
                    norm(run_split(f, Split(algs); dt, n_steps = ns, direction).u .- exact)
                end
                @test abs(convergence_slope(dts, errs) - expected) < 0.2
            end
        end
    end

    @testset "interval of each operator" begin
        dt = 0.2
        for (Split, expected) in (
            (LieTrotterGodunov, [(:a, 0.0, dt), (:b, 0.0, dt)]),
            (StrangMarchuk, [(:a, 0.0, dt / 2), (:b, 0.0, dt), (:a, dt / 2, dt / 2)]),
        )
            calls = []
            record(name) = (u, p, t, h) -> push!(calls, (name, t, h))
            f = CTS.OperatorSplitFunction(map(CTS.StepFunction ∘ record, (:a, :b)))
            alg = Split((DirectStep(), DirectStep()))
            integ = run_split(f, alg; dt, n_steps = 2)
            # Every operator covers the interval of the step from its start,
            # and the integrator time advances once per step.
            @test calls ==
                  vcat(expected, [(name, t + dt, h) for (name, t, h) in expected])
            @test integ.t ≈ 2 * dt
            # Backward in time, the intervals are negative.
            empty!(calls)
            integ = run_split(f, alg; dt, n_steps = 1, direction = -1)
            @test calls == [(name, -t, -h) for (name, t, h) in expected]
            @test integ.t ≈ -dt
        end
    end

    @testset "cache updates" begin
        dt = 0.1
        log = []
        hook(name) = (u, p, t) -> push!(log, (name, t, copy(u)))
        shift!(u, p, t, h) = (u .+= h; nothing)
        steps = map(name -> CTS.StepFunction(shift!; cache! = hook(name)), (:a, :b, :c))
        dss!, constrain_state! = hook(:dss), hook(:constrain)
        f = CTS.OperatorSplitFunction(steps; cache! = hook(:root), dss!, constrain_state!)
        algs = (DirectStep(), DirectStep(), DirectStep())
        integ = run_split(f, LieTrotterGodunov(algs); dt, n_steps = 1)
        names = first.(log)
        # At `init`, `initialize!` of each operator runs, which is its `cache!`,
        # once for the integrator of the operator and once for the split.
        @test names[1:6] == [:a, :b, :c, :a, :b, :c]
        # In the step, the first operator finds the cache consistent,
        # every other operator updates the cache before its step,
        # and each operator updates the cache after its step.
        # The end-of-step hooks of the split run once, last.
        @test names[7:end] == [:a, :b, :b, :c, :c, :dss, :constrain, :root]
        @test log[end][3] == integ.u
        @test log[end][2] == dt
    end

    @testset "cache updates with Strang splitting" begin
        log = Symbol[]
        hook(name) = (u, p, t) -> push!(log, name)
        shift!(u, p, t, h) = (u .+= h; nothing)
        steps = map(name -> CTS.StepFunction(shift!; cache! = hook(name)), (:a, :b, :c))
        f = CTS.OperatorSplitFunction(steps; cache! = hook(:root))
        alg = StrangMarchuk((DirectStep(), DirectStep(), DirectStep()))
        integ = CTS.init(CTS.ODEProblem(f, copy(Y0), (0.0, 1.0), nothing), alg; dt = 0.1)
        empty!(log)
        CTS.step!(integ)
        # Every operator except the first of the step updates the cache before its step,
        # including the operators of the second, reverse pass.
        @test log == [:a, :b, :b, :c, :c, :b, :b, :a, :a, :root]
    end

    @testset "solve! with saving and callbacks" begin
        # The cache holds a copy of the state, and the callbacks check that it is current.
        p = (; c = zeros(2))
        cache!(u, p, t) = (p.c .= u; nothing)
        seen = Float64[]
        check = function (integ)
            push!(seen, integ.t)
            @test integ.p.c == integ.u
            return nothing
        end
        T_exp! = (du, u, p, t) -> mul!(du, A, u)
        explicit_a = CTS.ClimaODEFunction(; T_exp!, cache!)
        step_b = CTS.StepFunction(exact_step(B); cache!)
        f = CTS.OperatorSplitFunction((explicit_a, step_b); cache!)
        prob = CTS.ODEProblem(f, copy(Y0), (0.0, 1.0), p)
        alg = StrangMarchuk((CTS.ExplicitAlgorithm(CTS.RK4()), DirectStep()))
        callback = CTS.CallbackSet(Callbacks.EveryXSimulationSteps(check, 1))
        integ = CTS.init(prob, alg; dt = 0.1, saveat = [0.3, 0.5, 1.0], callback)
        sol = CTS.solve!(integ)
        @test sol.t ≈ [0.3, 0.5, 1.0]
        @test seen ≈ 0.1:0.1:1.0
        @test sol.u[end] ≈ exp((A .+ B) .* 1.0) * Y0 rtol = 1.0e-2
    end

    @testset "Float32" begin
        steps = map(M -> CTS.StepFunction(exact_step(Float32.(M))), (A, B))
        f = CTS.OperatorSplitFunction(steps)
        prob = CTS.ODEProblem(f, Float32.(Y0), (0.0f0, 1.0f0), nothing)
        for Split in (LieTrotterGodunov, StrangMarchuk)
            integ = CTS.init(prob, Split((DirectStep(), DirectStep())); dt = 0.1f0)
            CTS.solve!(integ)
            @test eltype(integ.u) == Float32
            @test integ.t isa Float32
            @test integ.t == 1.0f0
        end
    end

    @testset "nested and flat Lie splitting" begin
        dt = 0.1
        ops = (
            CTS.ClimaODEFunction(; T_imp! = implicit_function(A)),
            CTS.StepFunction(exact_step(B)),
            CTS.ClimaODEFunction(; T_exp! = (du, u, p, t) -> mul!(du, A .+ B, u)),
        )
        algs = (imex, DirectStep(), CTS.ExplicitAlgorithm(CTS.SSP33ShuOsher()))
        flat_f = CTS.OperatorSplitFunction(ops)
        flat = run_split(flat_f, LieTrotterGodunov(algs); dt, n_steps = 5)
        nested_f = CTS.OperatorSplitFunction((ops[1], CTS.OperatorSplitFunction(ops[2:3])))
        nested_alg = LieTrotterGodunov((algs[1], LieTrotterGodunov(algs[2:3])))
        nested = run_split(nested_f, nested_alg; dt, n_steps = 5)
        @test nested.u == flat.u
    end

    @testset "one operator" begin
        dt = 0.1
        f = CTS.ClimaODEFunction(; T_imp! = implicit_function(A))
        direct = run_split(f, imex; dt, n_steps = 4)
        single = CTS.OperatorSplitFunction((f,))
        for Split in (LieTrotterGodunov, StrangMarchuk)
            split = run_split(single, Split((imex,)); dt, n_steps = 4)
            @test split.u == direct.u
        end
    end

    @testset "argument checks" begin
        step = CTS.StepFunction(exact_step(A))
        ode = CTS.ClimaODEFunction(; T_imp! = implicit_function(A))
        function init_with(f, alg)
            prob = CTS.ODEProblem(f, copy(Y0), (0.0, 1.0), nothing)
            return CTS.init(prob, alg; dt = 0.1)
        end
        @test_throws ArgumentError CTS.OperatorSplitFunction(())
        single_lie = LieTrotterGodunov((DirectStep(),))
        two_steps = CTS.OperatorSplitFunction((step, step))
        @test_throws ArgumentError init_with(two_steps, single_lie)
        @test_throws ArgumentError init_with(step, single_lie)
        @test_throws ArgumentError init_with(ode, DirectStep())
        # Each operator must suit its algorithm.
        for (fs, algs) in (
            ((step, ode), (imex, imex)),
            ((step, ode), (DirectStep(), DirectStep())),
            ((CTS.OperatorSplitFunction((step,)), ode), (imex, imex)),
        )
            f = CTS.OperatorSplitFunction(fs)
            @test_throws ArgumentError init_with(f, LieTrotterGodunov(algs))
        end
    end

    @testset "ITime steps" begin
        # The time span and a stop time give shortened steps with an odd number of seconds.
        float_step(M) = (u, p, t, dt) -> (u .= exp(M .* float(dt)) * u)
        a, b, c = (CTS.StepFunction(float_step(M)) for M in (A, B, C))
        direct = DirectStep()
        strang2 = StrangMarchuk((direct, direct))
        strang3 = StrangMarchuk((direct, direct, direct))
        ab = CTS.OperatorSplitFunction((a, b))
        bc = CTS.OperatorSplitFunction((b, c))
        explicit(M) = CTS.ClimaODEFunction(; T_exp! = (du, u, p, t) -> mul!(du, M, u))
        split_ab = CTS.SplitFunction(explicit(A), explicit(B))
        multirate = CTS.Multirate(CTS.ExplicitAlgorithm(CTS.RK4()), ForwardEulerForcing())
        cases = (
            (ab, strang2),
            (CTS.OperatorSplitFunction((a, b, c)), strang3),
            (CTS.OperatorSplitFunction((ab, c)), StrangMarchuk((strang2, direct))),
            (CTS.OperatorSplitFunction((a, bc)), StrangMarchuk((direct, strang2))),
            (CTS.OperatorSplitFunction((split_ab, c)), StrangMarchuk((multirate, direct))),
        )
        function run(f, alg, t0, tf, dt, tstop)
            prob = CTS.ODEProblem(f, copy(Y0), (t0, tf), nothing)
            kwargs = (; dt, fast_dt = oneunit(dt), tstops = [tstop], save_everystep = false)
            return CTS.solve!(CTS.init(prob, alg; kwargs...))
        end
        for (f, alg) in cases, dt in (5, 10)
            reference = run(f, alg, 0.0, 33.0, Float64(dt), 13.0)
            sol = run(f, alg, ITime(0), ITime(33), ITime(dt), ITime(13))
            @test last(sol.t) == ITime(33)
            @test last(sol.u) ≈ last(reference.u) rtol = 1e-12
        end
        # With steps in minutes, the operators have times in seconds.
        f, alg = first(cases)
        minutes(n) = ITime(n; period = Minute(1), epoch = DateTime(2000))
        prob = CTS.ODEProblem(f, copy(Y0), (minutes(0), minutes(5)), nothing)
        integ = CTS.init(prob, alg; dt = minutes(1))
        @test all(c -> c.t isa ITime{Int64, Second, DateTime}, integ.cache.integrators)
        CTS.solve!(integ)
        @test integ.u ≈ last(run(f, alg, 0.0, 300.0, 60.0, 120.0).u) rtol = 1e-12
        # A nested Strang split halves the time unit again.
        f, alg = cases[3]
        prob = CTS.ODEProblem(f, copy(Y0), (ITime(0), ITime(33)), nothing)
        integ = CTS.init(prob, alg; dt = ITime(5))
        nested = first(integ.cache.integrators)
        @test all(c -> c.t isa ITime{Int64, Microsecond}, nested.cache.integrators)
        # A period of several units has no exact half of an odd step.
        f, alg = first(cases)
        twos(n) = ITime(n; period = Second(2))
        prob = CTS.ODEProblem(f, copy(Y0), (twos(0), twos(3)), nothing)
        integ = CTS.init(prob, alg; dt = twos(1))
        @test_throws ArgumentError CTS.step!(integ)
    end

    @testset "initialize!" begin
        calls = Symbol[]
        cache!(u, p, t) = push!(calls, :cache)
        f = CTS.ClimaODEFunction(; T_imp! = implicit_function(A), cache!)
        CTS.init(CTS.ODEProblem(f, copy(Y0), (0.0, 1.0), nothing), imex; dt = 0.1)
        # By default, `init` runs `cache!`.
        @test calls == [:cache]
        empty!(calls)
        f = CTS.ClimaODEFunction(;
            T_imp! = implicit_function(A), cache!,
            initialize! = (u, p, t) -> push!(calls, :initialize),
        )
        CTS.init(CTS.ODEProblem(f, copy(Y0), (0.0, 1.0), nothing), imex; dt = 0.1)
        @test calls == [:initialize]
    end
end

end
