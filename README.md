# KDE.jl

基于 Improved Sheather-Jones (ISJ) 核密度估计插件. Inspired by [kdepy](https://kdepy.readthedocs.io/).

## 特性

- **🎯 多分派架构**: 使用 Julia 的多分派特性，通过 `BandwidthSelector` 抽象类型实现灵活的带宽选择策略
- **🚀 ISJ 算法**: 实现了 Botev 等人 (2010) 的定点迭代算法，提供比 Silverman 经验法则更优的带宽选择
- **🔄 可扩展**: 轻松添加新的带宽选择策略（如 LSCV、Cross-validation 等）
- **📊 自动适应**: 能够自动适应多峰分布和复杂密度函数

## 安装

```julia
import Pkg; Pkg.add("https://github.com/junyixu/KDE.jl.git")
```

## 使用方法

### 基本用法 - 多分派模式

```julia
using KDE
using Distributions

# 生成测试数据
data = [randn(500); randn(500) .+ 10.0]

# 使用 Silverman 经验法则（快速）
k_silverman = compute_kde(data, SilvermanSelector())

# 使用 ISJ 算法（精确）
k_isj = compute_kde(data, ISJSelector())

# 自定义 ISJ 参数
k_isj_custom = compute_kde(data, ISJSelector(npoints=1024, max_iter=15))
```


### 可视化示例

```julia
using CairoMakie
using Random
using KDE

Random.seed!(42)
data = [randn(500); randn(500) .+ 8.0]

# 比较不同策略
selectors = [
    ("Silverman", SilvermanSelector()),
    ("ISJ (Default)", ISJSelector()),
    ("ISJ (Custom)", ISJSelector(npoints=1024, max_iter=15))
]

fig = Figure(size=(1000, 600))
ax = Axis(fig[1, 1],
    title="Bandwidth Selection Strategies",
    xlabel="Value",
    ylabel="Density")

# 绘制直方图
hist!(ax, data, bins=50, color=(:gray, 0.2),
      normalization=:pdf, label="Raw Data")

# 绘制不同策略的 KDE
for (name, sel) in selectors
    k = compute_kde(data, sel)
    lines!(ax, k.x, k.density, label=name, linewidth=3)
end

axislegend(ax, position=:rt)
fig
```

## API 文档

### 类型层次结构

```julia
abstract type BandwidthSelector end

struct SilvermanSelector <: BandwidthSelector end
struct ISJSelector <: BandwidthSelector
    npoints::Int
    max_iter::Int
end
```

### 核心函数

#### `compute_kde`

```julia
compute_kde(data::AbstractVector{<:Real}, selector::BandwidthSelector; kernel=Normal, kwargs...)
```

**参数:**
- `data::AbstractVector{<:Real}`: 输入数据向量
- `selector::BandwidthSelector`: 带宽选择策略
  - `SilvermanSelector()`: Silverman 经验法则
  - `ISJSelector(; npoints=2048, max_iter=10)`: ISJ 算法
- `kernel=Normal`: 核函数类型（默认正态分布）
- `kwargs...`: 其他传递给底层 KDE 函数的关键字参数

**返回值:**
- `UnivariateKDE`: 核密度估计对象，包含 `.x`（网格点）和 `.density`（密度值）

#### `kde_isj` (便捷包装器)

```julia
kde_isj(data; npoints=2048, kernel=Normal)
```

等价于 `compute_kde(data, ISJSelector(npoints=npoints))`。


## 算法原理

### ISJ vs Silverman

| 方法 | 优点 | 缺点 | 适用场景 |
|------|------|------|----------|
| **Silverman** | 计算快速，稳健 | 对多峰分布过度平滑 | 单峰分布，快速估计 |
| **ISJ** | 自适应，精确 | 计算较慢 | 多峰分布，复杂密度 |

### ISJ 定点迭代算法

基于 Botev 等人 (2010) 的扩散方程方法：

1. **线性分箱**: 将数据离散化到网格上
2. **频域变换**: 使用 FFT 转换到频域
3. **定点迭代**: 求解最优扩散时间 t*
   ```
   γ(t) = |2N√π Σ k⁵|φ_k|² exp(-π²k²t)|^(-2/5)
   t* = 0.5t* + 0.5γ(t*)
   ```
4. **带宽计算**: h = R√t*，其中 R 是数据范围
5. **卷积**: 在频域与核函数卷积并逆变换

## 性能特点

- **复杂度**: O(N log N)（主要来自 FFT）
- **迭代次数**: 10 次（默认，通常收敛）
- **数值稳定**: 包含 `clamp()`, `eps()`, `abs()` 等保护机制

## Reference

### ISJ 算法
Botev, Z. I., Grotowski, J. F., & Kroese, D. P. (2010).
Kernel density estimation via diffusion.
The Annals of Statistics, 38(5), 2916-2957.
https://doi.org/10.1214/09-AOS754

### Silverman 法则
Silverman, B. W. (1986). Density Estimation for Statistics and Data Analysis.
Chapman and Hall/CRC.

## TODO

- [ ] 添加 LSCV (Least-Squares Cross-Validation) 策略
- [ ] 添加多变量 KDE 支持
- [ ] 集成基准测试
