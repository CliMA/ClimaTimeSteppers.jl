#=
julia --project=test
using Revise; include("test/solvers/operator_splitting.jl")
=#
using ClimaTimeSteppers, LinearAlgebra, Test
import ClimaTimeSteppers as CTS
import LinearAlgebra: mul!, norm

# Two linear operators that do not commute.
# Each `StepFunction` advances its operator exactly,
# so the error of a split is the splitting error alone.
const A = [-1.0 2.0; 0.0 -0.5]
const B = [0.0 -1.0; 1.0 -0.2]
const Y0 = [1.0, 0.5]
const Id2 = [1.0 0.0; 0.0 1.0]
exact_step(M) = (u, p, t, dt) -> (u .= exp(M .* dt) * u)

implicit_function(M) = CTS.ODEFunction(
    (du, u, p, t) -> mul!(du, M, u);
    jac_prototype = zeros(2, 2),
    Wfact = (W, u, p, dtγ, t) -> (W .= dtγ .* M .- Id2),
)
const imex = CTS.IMEXAlgorithm(CTS.ARS343(), CTS.NewtonsMethod(; max_iters = 2))

function run_split(f, alg; dt, n_steps, p = nothing)
    integ = CTS.init(CTS.ODEProblem(f, copy(Y0), (0.0, dt * n_steps), p), alg; dt)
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
        exact_operators = CTS.OperatorSplitFunction((
            CTS.StepFunction(exact_step(A)), CTS.StepFunction(exact_step(B)),
        ))
        ode_operators = CTS.OperatorSplitFunction((
            CTS.ClimaODEFunction(; T_imp! = implicit_function(A)),
            CTS.ClimaODEFunction(; T_exp! = (du, u, p, t) -> mul!(du, B, u)),
        ))
        explicit = CTS.ExplicitAlgorithm(CTS.RK4())
        for (f, algs) in (
                (exact_operators, (DirectStep(), DirectStep())),
                (ode_operators, (imex, explicit)),
            ),
            (Split, expected) in ((LieTrotterGodunov, 1), (StrangMarchuk, 2))

            errs = map(zip(dts, n_steps)) do (dt, ns)
                norm(run_split(f, Split(algs); dt, n_steps = ns).u .- exact)
            end
            @test abs(convergence_slope(dts, errs) - expected) < 0.2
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
            f = CTS.OperatorSplitFunction((
                CTS.StepFunction(record(:a)), CTS.StepFunction(record(:b)),
            ))
            integ = run_split(f, Split((DirectStep(), DirectStep())); dt, n_steps = 2)
            # Every operator covers the interval of the step from its start,
            # and the integrator time advances once per step.
            @test calls ==
                  vcat(expected, [(name, t + dt, h) for (name, t, h) in expected])
            @test integ.t ≈ 2 * dt
        end
    end

    @testset "cache updates" begin
        dt = 0.1
        log = []
        hook(name) = (u, p, t) -> push!(log, (name, t, copy(u)))
        shift!(u, p, t, h) = (u .+= h; nothing)
        f = CTS.OperatorSplitFunction(
            (
                CTS.StepFunction(shift!; cache! = hook(:a)),
                CTS.StepFunction(shift!; cache! = hook(:b)),
                CTS.StepFunction(shift!; cache! = hook(:c)),
            );
            cache! = hook(:root),
            dss! = (u, p, t) -> push!(log, (:dss, t, copy(u))),
            constrain_state! = (u, p, t) -> push!(log, (:constrain, t, copy(u))),
        )
        integ = run_split(
            f, LieTrotterGodunov((DirectStep(), DirectStep(), DirectStep())); dt,
            n_steps = 1,
        )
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

    @testset "nested and flat Lie splitting" begin
        dt = 0.1
        ops = (
            CTS.ClimaODEFunction(; T_imp! = implicit_function(A)),
            CTS.StepFunction(exact_step(B)),
            CTS.ClimaODEFunction(; T_exp! = (du, u, p, t) -> mul!(du, A .+ B, u)),
        )
        algs = (imex, DirectStep(), CTS.ExplicitAlgorithm(CTS.SSP33ShuOsher()))
        flat = run_split(
            CTS.OperatorSplitFunction(ops), LieTrotterGodunov(algs); dt, n_steps = 5,
        )
        nested = run_split(
            CTS.OperatorSplitFunction((
                ops[1], CTS.OperatorSplitFunction((ops[2], ops[3])),
            )),
            LieTrotterGodunov((algs[1], LieTrotterGodunov((algs[2], algs[3])))); dt,
            n_steps = 5,
        )
        @test nested.u == flat.u
    end

    @testset "one operator" begin
        dt = 0.1
        f = CTS.ClimaODEFunction(; T_imp! = implicit_function(A))
        direct = run_split(f, imex; dt, n_steps = 4)
        for Split in (LieTrotterGodunov, StrangMarchuk)
            split =
                run_split(CTS.OperatorSplitFunction((f,)), Split((imex,)); dt, n_steps = 4)
            @test split.u == direct.u
        end
    end

    @testset "argument checks" begin
        step = CTS.StepFunction(exact_step(A))
        @test_throws ArgumentError CTS.OperatorSplitFunction(())
        prob = CTS.ODEProblem(
            CTS.OperatorSplitFunction((step, step)),
            copy(Y0),
            (0.0, 1.0),
            nothing,
        )
        @test_throws ArgumentError CTS.init(
            prob,
            LieTrotterGodunov((DirectStep(),));
            dt = 0.1,
        )
        @test_throws ArgumentError CTS.init(
            CTS.ODEProblem(step, copy(Y0), (0.0, 1.0), nothing),
            LieTrotterGodunov((DirectStep(),));
            dt = 0.1,
        )
        @test_throws ArgumentError CTS.init(
            CTS.ODEProblem(CTS.ClimaODEFunction(; T_imp! = implicit_function(A)), copy(Y0),
                (0.0, 1.0), nothing),
            DirectStep();
            dt = 0.1,
        )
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
