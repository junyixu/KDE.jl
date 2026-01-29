using Random
using CairoMakie
using KDE
using KernelDensity

begin
    Random.seed!(42)

    # 准备双峰分布数据
    data = [randn(500); randn(500) .+ 8.0]

    # 使用多分派模式灵活切换不同的 Selector
    selectors = [
        ("Silverman", SilvermanSelector()),
        ("ISJ (Default)", ISJSelector()),
        ("ISJ (Custom)", ISJSelector(npoints=1024, max_iter=15))
    ]

    fig = Figure(size=(1000, 600))
    ax = Axis(fig[1, 1],
        title="Bandwidth Selection Strategies: Multiple Dispatch Pattern",
        xlabel="Value",
        ylabel="Density",
        xgridvisible=true,
        ygridvisible=true)

    # 绘制原始数据直方图
    hist!(ax, data, bins=50, color=(:gray, 0.2),
          normalization=:pdf, label="Raw Data")

    # 使用循环遍历不同的 selector
    for (name, sel) in selectors
        k = compute_kde(data, sel)
        lines!(ax, k.x, k.density, label=name, linewidth=3)
    end

    axislegend(ax, position=:rt, tellheight=false)
    fig
end
