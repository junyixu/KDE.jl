module KDE

import KernelDensity
using KernelDensity: twoπ, pdf
using KernelDensity: Normal, kernel_dist, std, kde_boundary, kde_range, tabulate, conv
using KernelDensity: rfft, irfft


# Export public API
export BandwidthSelector, SilvermanSelector, ISJSelector, kde

"""
    BandwidthSelector

Abstract type for bandwidth selection strategies in kernel density estimation.
"""
abstract type BandwidthSelector end

"""
    SilvermanSelector() <: BandwidthSelector

Bandwidth selector using Silverman's rule of thumb.
Suitable for simple unimodal distributions.

# References
Silverman, B. W. (1986). Density Estimation for Statistics and Data Analysis.
"""
struct SilvermanSelector <: BandwidthSelector end

"""
    ISJSelector(; npoints=2048, max_iter=10) <: BandwidthSelector

Bandwidth selector using the Improved Sheather-Jones (ISJ) algorithm based on
Botev et al. (2010) fixed-point iteration method. More accurate for multimodal
and complex distributions.

# Arguments
- `npoints::Int=2048`: Number of grid points for discretization
- `max_iter::Int=10`: Maximum number of fixed-point iterations

# References
Botev, Z. I., Grotowski, J. F., & Kroese, D. P. (2010).
Kernel density estimation via diffusion.
The Annals of Statistics, 38(5), 2916-2957.
"""
struct ISJSelector <: BandwidthSelector
    npoints::Int
    max_iter::Int

    ISJSelector(; npoints::Int=2048, max_iter::Int=10) = new(npoints, max_iter)
end

"""
    kde(data::AbstractVector{<:Real}, selector::BandwidthSelector; kernel=Normal, kwargs...)

Compute kernel density estimate using the specified bandwidth selector strategy.

This function uses multiple dispatch to select the appropriate bandwidth selection
algorithm based on the `selector` type.

# Arguments
- `data::AbstractVector{<:Real}`: Input data vector
- `selector::BandwidthSelector`: Bandwidth selection strategy
- `kernel=Normal`: Kernel function type
- `kwargs...`: Additional keyword arguments passed to underlying KDE functions

# Returns
- `UnivariateKDE`: Kernel density estimate object

# Examples
```julia
using KDE
using Distributions

data = randn(1000)

# Using Silverman's rule (fast)
k_silverman = kde(data, SilvermanSelector())

# Using ISJ algorithm (more accurate)
k_isj = kde(data, ISJSelector())

# Custom parameters
k_isj_custom = kde(data, ISJSelector(npoints=1024, max_iter=15))
```
"""
function kde(data::AbstractVector{<:Real}, ::SilvermanSelector; kernel=Normal, kwargs...)
    return KernelDensity.kde(data; kernel=kernel, kwargs...)
end

function kde(data::AbstractVector{<:Real}, sel::ISJSelector; kernel=Normal, kwargs...)
    N = length(data)

    # Step 1: Initial binning using KernelDensity.tabulate
    # Use a rough bandwidth to determine boundaries
    h_init = std(data) * N^(-0.2)
    lo, hi = kde_boundary(data, h_init)
    midpoints = kde_range((lo, hi), sel.npoints)
    k_raw = tabulate(data, midpoints)

    # Step 2: ISJ fixed-point iteration (core numerical algorithm)
    ft = rfft(k_raw.density)
    K = length(ft)
    k_sq = (0:K-1).^2
    a_k_sq = abs2.(ft)
    R = hi - lo

    # Fixed-point iteration for optimal diffusion time
    t_star = 0.01
    for _ in 1:sel.max_iter
        # Compute functional γ(t) based on Botev et al. (2010)
        exp_term = exp.(-k_sq[2:end] .* (pi^2 * t_star))
        sum_val = sum((k_sq[2:end].^5) .* a_k_sq[2:end] .* exp_term)

        # Ensure numerical stability
        inner = abs(2.0 * N * sqrt(pi) * sum_val) + eps()
        t_next = inner^(-2/5)

        # Apply damping to prevent oscillations
        t_star = 0.5 * t_star + 0.5 * t_next
    end

    # Clamp to prevent bandwidth from approaching 0 or infinity
    t_star = clamp(t_star, 1e-8, 0.1)
    optimal_h = sqrt(t_star) * R

    # Step 3: Perform convolution
    dist = kernel_dist(kernel, optimal_h)
    return conv(k_raw, dist)
end

# Backward compatibility: keep old function name as convenience wrapper
"""
    kde_isj(data; npoints=2048, kernel=Normal)

Convenience wrapper for `kde(data, ISJSelector(npoints=npoints, max_iter=10))`.

See [`kde`](@ref) and [`ISJSelector`](@ref) for more details.
"""
function kde_isj(data::AbstractVector{<:Real}; npoints::Int=2048, kernel=Normal)
    return kde(data, ISJSelector(npoints=npoints), kernel=kernel)
end

export kde_isj

end # module
