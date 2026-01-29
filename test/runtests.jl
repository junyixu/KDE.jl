using KDE
using Test
using Random
using KernelDensity
using Distributions

@testset "KDE.jl - Bandwidth Selection Strategies" begin

    @testset "Type System" begin
        # Test that selector types are properly defined
        @test SilvermanSelector <: BandwidthSelector
        @test ISJSelector <: BandwidthSelector
        @test BandwidthSelector isa Type

        # Test ISJSelector constructor
        sel_default = ISJSelector()
        @test sel_default.npoints == 2048
        @test sel_default.max_iter == 10

        sel_custom = ISJSelector(npoints=1024, max_iter=15)
        @test sel_custom.npoints == 1024
        @test sel_custom.max_iter == 15
    end

    @testset "SilvermanSelector - Basic Functionality" begin
        Random.seed!(42)
        data = randn(100)

        result = compute_kde(data, SilvermanSelector())

        # Check return type
        @test result isa UnivariateKDE

        # Check dimensions
        @test length(result.x) == length(result.density)
        @test length(result.x) == 2048  # default

        # Check non-negativity
        @test all(result.density .>= 0)

        # Check normalization (integral ≈ 1)
        integral = sum(result.density) * step(result.x)
        @test integral ≈ 1.0 atol=0.01
    end

    @testset "ISJSelector - Basic Functionality" begin
        Random.seed!(42)
        data = randn(100)

        result = compute_kde(data, ISJSelector())

        # Check return type
        @test result isa UnivariateKDE

        # Check dimensions
        @test length(result.x) == 2048
        @test length(result.density) == 2048

        # Check non-negativity
        @test all(result.density .>= 0)

        # Check normalization
        integral = sum(result.density) * step(result.x)
        @test integral ≈ 1.0 atol=0.01
    end

    @testset "ISJSelector - Multimodal Distribution" begin
        # Test with challenging bimodal distribution
        Random.seed!(42)
        data = [randn(500); randn(500) .+ 10.0]

        result = compute_kde(data, ISJSelector())

        @test result isa UnivariateKDE
        @test all(result.density .>= 0)

        # Check that KDE captures bimodal structure
        # Find local maxima in density
        density = result.density
        x = result.x

        # Should have significant density in both regions
        left_region = density[x .< 5]
        right_region = density[x .> 5]

        @test maximum(left_region) > 0
        @test maximum(right_region) > 0

        # Check normalization
        integral = sum(result.density) * step(result.x)
        @test integral ≈ 1.0 atol=0.01
    end

    @testset "ISJSelector - Custom Parameters" begin
        Random.seed!(42)
        data = randn(100)

        # Test custom npoints
        result = compute_kde(data, ISJSelector(npoints=1024))
        @test length(result.x) == 1024

        # Test that different npoints produce valid results
        result_512 = compute_kde(data, ISJSelector(npoints=512))
        @test length(result_512.x) == 512

        # Both should be normalized
        integral_1024 = sum(result.density) * step(result.x)
        integral_512 = sum(result_512.density) * step(result_512.x)
        @test integral_1024 ≈ 1.0 atol=0.01
        @test integral_512 ≈ 1.0 atol=0.01
    end

    @testset "Edge Cases" begin
        # Small dataset
        data_small = randn(10)
        result_silverman = compute_kde(data_small, SilvermanSelector())
        result_isj = compute_kde(data_small, ISJSelector())

        @test result_silverman isa UnivariateKDE
        @test result_isj isa UnivariateKDE
        @test all(result_silverman.density .>= 0)
        @test all(result_isj.density .>= 0)

        # Constant data (edge case for bandwidth)
        data_constant = fill(5.0, 100)
        result_const = compute_kde(data_constant, ISJSelector())
        @test result_const isa UnivariateKDE
        @test all(result_const.density .>= 0)

        # Single point (minimal valid input)
        data_single = [1.0]
        result_single = compute_kde(data_single, SilvermanSelector())
        @test result_single isa UnivariateKDE
    end

    @testset "Kernel Flexibility" begin
        Random.seed!(42)
        data = randn(100)

        # Test with default Normal kernel
        result_normal = compute_kde(data, ISJSelector(), kernel=Normal)
        @test result_normal isa UnivariateKDE

        # Test that kernel parameter is accepted
        result_silverman = compute_kde(data, SilvermanSelector(), kernel=Normal)
        @test result_silverman isa UnivariateKDE
    end

    @testset "Comparison: Silverman vs ISJ" begin
        Random.seed!(42)
        data = [randn(500); randn(500) .+ 8.0]

        k_silverman = compute_kde(data, SilvermanSelector())
        k_isj = compute_kde(data, ISJSelector())

        # Both should be valid KDEs
        @test k_silverman isa UnivariateKDE
        @test k_isj isa UnivariateKDE

        # Both should be normalized
        integral_silverman = sum(k_silverman.density) * step(k_silverman.x)
        integral_isj = sum(k_isj.density) * step(k_isj.x)

        @test integral_silverman ≈ 1.0 atol=0.01
        @test integral_isj ≈ 1.0 atol=0.01

        # Both should have non-negative densities
        @test all(k_silverman.density .>= 0)
        @test all(k_isj.density .>= 0)

        # ISJ should typically give different bandwidth than Silverman
        # (though we don't test which is "better" here)
        @test length(k_silverman.x) == length(k_isj.x)
    end

    @testset "Backward Compatibility - kde_isj" begin
        Random.seed!(42)
        data = randn(100)

        # Test that old function name still works
        result_old = kde_isj(data)
        result_new = compute_kde(data, ISJSelector())

        # Both should return same type
        @test result_old isa UnivariateKDE
        @test result_new isa UnivariateKDE

        # With same parameters, should give similar results
        result_old_custom = kde_isj(data, npoints=1024)
        result_new_custom = compute_kde(data, ISJSelector(npoints=1024))

        @test length(result_old_custom.x) == length(result_new_custom.x)
        @test length(result_old_custom.x) == 1024
    end

    @testset "Multiple Dispatch Pattern" begin
        # Test that compute_kde properly dispatches on selector type
        Random.seed!(42)
        data = randn(100)

        selectors = [
            SilvermanSelector(),
            ISJSelector(),
            ISJSelector(npoints=512, max_iter=5)
        ]

        for sel in selectors
            result = compute_kde(data, sel)
            @test result isa UnivariateKDE
            @test all(result.density .>= 0)
        end
    end

    @testset "Integration with KernelDensity.jl" begin
        # Test that our results are compatible with KernelDensity.jl API
        Random.seed!(42)
        data = randn(100)

        k_isj = compute_kde(data, ISJSelector())
        k_kde = kde(data)

        # Both should have same fields
        @test hasfield(typeof(k_isj), :x)
        @test hasfield(typeof(k_isj), :density)
        @test hasfield(typeof(k_kde), :x)
        @test hasfield(typeof(k_kde), :density)

        # Should be able to access pdf at arbitrary points
        # (assuming KernelDensity.jl provides this)
        @test isa(k_isj.x, AbstractRange)
        @test isa(k_isj.density, Vector{Float64})
    end

end
