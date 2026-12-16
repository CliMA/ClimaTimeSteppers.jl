using Test
import Base.Broadcast: broadcasted, materialize
using StaticArrays
using ClimaTimeSteppers:
    SparseCoeffs,
    fused_increment,
    fused_increment!,
    assign_fused_increment!,
    assign_with_increments!,
    fused_raw_increment,
    zero_coeff
using Random

mat(args...) = materialize(args...)
function dummy_coeffs(S)
    Random.seed!(1234)
    coeffs = rand(S...)
    for I in eachindex(coeffs)
        rand() < 0.5 && continue
        coeffs[I] = 0
    end
    return coeffs
end

function dummy_coeffs_example(S)
    Random.seed!(1234)
    coeffs = rand(S...)
    coeffs[1] = 0
    coeffs[5] = 0
    coeffs[6] = 0
    coeffs[9] = 0
    coeffs[10] = 0
    coeffs[11] = 0
    coeffs[13] = 0
    coeffs[14] = 0
    coeffs[15] = 0
    coeffs[16] = 0
    return SArray{Tuple{S...}}(coeffs)
end

@testset "Test indices" begin
    S = (3, 3)
    coeffs = dummy_coeffs(S)
    mask = BitArray(iszero.(coeffs))
    TMC = typeof(SparseCoeffs(coeffs))
    for i in 1:S[1], j in 1:S[2]
        @test zero_coeff(TMC, i, j) == mask[i, j]
    end
    S = (3,)
    coeffs = dummy_coeffs(S)
    mask = BitArray(iszero.(coeffs))
    TMC = typeof(SparseCoeffs(coeffs))
    for i in 1:S[1]
        @test zero_coeff(TMC, i) == mask[i]
    end
end

import Random
@testset "increment 2D" begin
    FT = Float64
    U = FT[1, 2, 3]
    u = FT[1, 2, 3]
    tend = ntuple(i -> u .* i, 3)
    coeffs = dummy_coeffs((3, 3))
    coeffs .= 0
    sc = SparseCoeffs(coeffs)
    dt = 0.5
    # edge case: zero coeffs
    @test mat(fused_increment(u, dt, sc, tend, Val(3))) == u
    @test isnothing(fused_increment!(u, dt, sc, tend, Val(3)))
    U_zero = zero(u)
    assign_fused_increment!(U_zero, u, dt, sc, tend, Val(3))
    @test U_zero == u

    FT = Float64
    u = FT[1, 2, 3]
    tend = ntuple(i -> u .* (i + 3), 3)
    coeffs = dummy_coeffs((3, 3))
    coeffs .= 1
    sc = SparseCoeffs(coeffs)
    dt = 0.5

    @test mat(fused_increment(u, dt, sc, tend, Val(1))) == u

    bc2 = broadcasted(+, u, broadcasted(*, dt * coeffs[2, 1], tend[1]))
    @test mat(fused_increment(u, dt, sc, tend, Val(2))) == mat(bc2)
    @test mat(fused_increment(u, dt, sc, tend, Val(2))) ==
          @. u + dt * coeffs[2, 1] * tend[1]

    bc3 = broadcasted(
        +,
        u,
        broadcasted(*, dt * coeffs[3, 1], tend[1]),
        broadcasted(*, dt * coeffs[3, 2], tend[2]),
    )
    @test mat(fused_increment(u, dt, sc, tend, Val(3))) == mat(bc3)

    @test materialize(bc2) == @. u + dt * coeffs[2, 1] * tend[1]

    assign_fused_increment!(U, u, dt, sc, tend, Val(2))
    @test U == @. u + dt * coeffs[2, 1] * tend[1]

    FT = Float64
    u = FT[1, 2, 3]
    tend = ntuple(i -> u .* (i + 1), 3)
    coeffs = dummy_coeffs_example((4, 4))
    sc = SparseCoeffs(coeffs)
    dt = 0.5

    # Row 4 has nonzero coefficients at columns 1, 2, 3
    expected = @. u + dt * coeffs[4, 1] * tend[1] + dt * coeffs[4, 2] * tend[2] +
       dt * coeffs[4, 3] * tend[3]
    @test mat(fused_increment(u, dt, sc, tend, Val(4))) ≈ expected
    fused_increment!(u, dt, sc, tend, Val(4))
    @test u ≈ expected
end

@testset "increment 1D" begin
    FT = Float64
    U = FT[1, 2, 3]
    u = FT[1, 2, 3]
    tend = ntuple(i -> u .* i, 3)
    coeffs = dummy_coeffs((3,))
    coeffs .= 0
    sc = SparseCoeffs(coeffs)
    dt = 0.5
    # Edge case (zero coeffs)
    @test mat(fused_increment(u, dt, sc, tend, Val(1))) == u
    @test isnothing(fused_increment!(u, dt, sc, tend, Val(1)))
    U_zero = zero(u)
    assign_fused_increment!(U_zero, u, dt, sc, tend, Val(1))
    @test U_zero == u

    FT = Float64
    u = FT[1, 2, 3]
    tend = ntuple(i -> u .* i, 3)
    coeffs = dummy_coeffs((3,))
    coeffs .= 1
    sc = SparseCoeffs(coeffs)
    dt = 0.5

    bc2 = broadcasted(+, u, broadcasted(*, dt * coeffs[1], tend[1]))
    @test mat(fused_increment(u, dt, sc, tend, Val(1))) == mat(bc2)

    bc3 = broadcasted(
        +,
        u,
        broadcasted(*, dt * coeffs[1], tend[1]),
        broadcasted(*, dt * coeffs[2], tend[2]),
    )
    @test mat(fused_increment(u, dt, sc, tend, Val(2))) == mat(bc3)

    @test Base.Broadcast.materialize(bc2) == @. u + dt * coeffs[1] * tend[1]

    assign_fused_increment!(U, u, dt, sc, tend, Val(1))
    @test U == @. u + dt * coeffs[1] * tend[1]
end

@testset "increment 1D mask" begin
    FT = Float64
    u = FT[1, 2, 3]
    tend = ntuple(i -> u .* i, 3)
    coeffs = dummy_coeffs((3,))
    coeffs .= 1
    coeffs[2] = 0
    sc = SparseCoeffs(coeffs)
    dt = 0.5

    bc3 = broadcasted(+, u, broadcasted(*, dt * coeffs[1], tend[1]))
    @test mat(fused_increment(u, dt, sc, tend, Val(2))) == mat(bc3)
end

@testset "increment 2D mask" begin
    FT = Float64
    u = FT[1, 2, 3]
    tend = ntuple(i -> u .* i, 3)
    coeffs = dummy_coeffs((3, 3))
    coeffs .= 1
    coeffs[3, 2] = 0
    sc = SparseCoeffs(coeffs)
    dt = 0.5

    bc3 = broadcasted(+, u, broadcasted(*, dt * coeffs[3, 1], tend[1]))
    @test mat(fused_increment(u, dt, sc, tend, Val(3))) == mat(bc3)
end
@testset "raw increment 1D" begin
    FT = Float64
    u = FT[1, 2, 3]
    tend = ntuple(i -> u .* i, 3)
    coeffs = dummy_coeffs((3,))
    coeffs .= 0
    sc = SparseCoeffs(coeffs)
    dt = 0.5
    @test isnothing(fused_raw_increment(dt, sc, tend, Val(1)))

    coeffs .= 1
    coeffs[2] = 0
    sc = SparseCoeffs(coeffs)
    bc = broadcasted(*, dt * coeffs[1], tend[1])
    @test fused_raw_increment(dt, sc, tend, Val(2)) == bc

    coeffs .= 1
    sc = SparseCoeffs(coeffs)
    bc2 = broadcasted(+,
        broadcasted(*, dt * coeffs[1], tend[1]),
        broadcasted(*, dt * coeffs[2], tend[2]),
    )
    @test fused_raw_increment(dt, sc, tend, Val(2)) == bc2
end

@testset "raw increment 2D" begin
    FT = Float64
    u = FT[1, 2, 3]
    tend = ntuple(i -> u .* i, 3)
    coeffs = dummy_coeffs((3, 3))
    coeffs .= 0
    sc = SparseCoeffs(coeffs)
    dt = 0.5
    @test isnothing(fused_raw_increment(dt, sc, tend, Val(1)))

    coeffs .= 1
    coeffs[3, 2] = 0
    sc = SparseCoeffs(coeffs)
    bc = broadcasted(*, dt * coeffs[3, 1], tend[1])
    @test fused_raw_increment(dt, sc, tend, Val(3)) == bc

    coeffs .= 1
    sc = SparseCoeffs(coeffs)
    bc2 = broadcasted(+,
        broadcasted(*, dt * coeffs[3, 1], tend[1]),
        broadcasted(*, dt * coeffs[3, 2], tend[2]),
    )
    @test fused_raw_increment(dt, sc, tend, Val(3)) == bc2
end

# Regression: the kernel-fusion branch added `fused_raw_increment` without the
# `float(dt)` cast that `fused_increment!`/`assign_fused_increment!` apply.
# This broke ClimaCoupler downstream tests that pass `ClimaUtilities.ITime`
# as `dt`, since `ITime * Float` errors on purpose.
@testset "fused_raw_increment casts dt to float" begin
    struct ITimeMock
        t::Float64
    end
    Base.float(x::ITimeMock) = x.t
    Base.:*(::ITimeMock, ::Real) =
        error("ITimeMock * Real not allowed; cast first")
    Base.:*(::Real, ::ITimeMock) =
        error("Real * ITimeMock not allowed; cast first")

    FT = Float64
    tend = ntuple(i -> FT[1, 2, 3] .* i, 3)
    coeffs = ones(FT, 3, 3)
    sc = SparseCoeffs(coeffs)
    dt = ITimeMock(0.5)

    # Should not throw: float(dt) is applied at the entry point.
    bc1 = fused_raw_increment(dt, sc, tend, Val(2))
    @test mat(bc1) ≈ @. 0.5 * coeffs[2, 1] * tend[1]

    # 1D path
    sc1 = SparseCoeffs(ones(FT, 3))
    bc2 = fused_raw_increment(dt, sc1, tend, Val(2))
    @test mat(bc2) ≈ @. 0.5 * 1 * tend[1] + 0.5 * 1 * tend[2]
end

@testset "assign_with_increments!" begin
    FT = Float64
    base = FT[1, 2, 3]
    tend = (FT[4, 5, 6], FT[7, 8, 9])
    inc_exp = broadcasted(*, 0.5, tend[1])
    inc_imp = broadcasted(*, 0.25, tend[2])
    U = zero(base)

    assign_with_increments!(U, base, nothing, nothing)
    @test U == base

    assign_with_increments!(U, base, nothing, inc_imp)
    @test U ≈ @. base + 0.25 * tend[2]

    assign_with_increments!(U, base, inc_exp, nothing)
    @test U ≈ @. base + 0.5 * tend[1]

    assign_with_increments!(U, base, inc_exp, inc_imp)
    @test U ≈ @. base + 0.5 * tend[1] + 0.25 * tend[2]
end
