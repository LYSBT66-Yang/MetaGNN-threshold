import numpy as np
import matplotlib.pyplot as plt
import torch

# 你的导入
from data import MetaPopulationGraph
from dynamics import SimulationConfig

# 强制 matplotlib 弹出窗口
plt.rcParams['figure.figsize'] = (16, 6)
plt.rcParams['figure.dpi'] = 150
plt.ion()  # 互动模式打开


def plot_figure2_like_paper(graph: MetaPopulationGraph, config: SimulationConfig):
    rng = np.random.default_rng(42)
    alphas = config.alpha_values()

    beta_scales = [0.8, 1.0, 1.2]
    colors = ["#ff7f7f", "#63a0ff", "#6aff63"]
    labels = [r"$\beta=0.8$", r"$\beta=1.0$", r"$\beta=1.2$"]

    N = graph.num_nodes
    pop = graph.populations.cpu().numpy()
    mobility = graph.edge_attr.squeeze(-1).cpu().numpy()
    beta_intra = graph.beta_intra.cpu().numpy()

    pop_curves = []
    com_curves = []

    print("✅ 正在计算论文 Fig2 曲线...")

    for beta in beta_scales:
        pop_curve = []
        com_curve = []

        for alpha in alphas:
            aware_list = []
            active_list = []

            for _ in range(config.trials_per_alpha):
                U = pop.copy()
                S = np.zeros_like(U)
                R = np.zeros_like(U)

                seed_node = rng.integers(0, N)
                initial = max(1, int(pop[seed_node] * config.seed_infected_fraction))
                S[seed_node] = initial
                U[seed_node] -= initial

                for __ in range(config.steps):
                    s_ratio = S / np.maximum(pop, 1)
                    local = beta * beta_intra * s_ratio
                    inter = alpha * mobility @ s_ratio
                    spread_prob = 1 - np.exp(-(local + inter))
                    spread_prob = np.clip(spread_prob, 0, 1)

                    new_S = rng.binomial(U, spread_prob)

                    sr_ratio = (S + R) / np.maximum(pop, 1)
                    stifle_prob = 1 - np.exp(-sr_ratio)
                    stifle_prob = np.clip(stifle_prob, 0, 1)
                    new_R = rng.binomial(S, stifle_prob)

                    U -= new_S
                    S += new_S - new_R
                    R += new_R

                    if S.sum() == 0:
                        break

                aware = (S + R) / np.maximum(pop, 1)
                active = (aware >= config.outbreak_fraction).astype(np.float32)

                aware_list.append(aware.mean())
                active_list.append(active.mean())

            pop_curve.append(np.mean(aware_list))
            com_curve.append(np.mean(active_list))

        pop_curves.append(pop_curve)
        com_curves.append(com_curve)

    print("✅ 计算完成，正在绘制论文图...")

    # --------------------------
    # 画图（强制显示）
    # --------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), dpi=150)

    # 左图
    for i in range(3):
        ax1.plot(alphas, pop_curves[i], label=labels[i], linewidth=3, color=colors[i])
    ax1.set_title("Population-Level Adoption", fontsize=16, fontweight='bold')
    ax1.set_xlabel("Inter-population coupling α", fontsize=12)
    ax1.set_ylabel("Mean final aware fraction", fontsize=12)
    ax1.grid(alpha=0.3, linestyle=':')
    ax1.legend(fontsize=12)
    ax1.set_ylim(0, 1.02)

    # 右图
    for i in range(3):
        ax2.plot(alphas, com_curves[i], label=labels[i], linewidth=3, color=colors[i])
    ax2.set_title("Community-Level Adoption", fontsize=16, fontweight='bold')
    ax2.set_xlabel("Inter-population coupling α", fontsize=12)
    ax2.set_ylabel("Fraction of activated communities", fontsize=12)
    ax2.grid(alpha=0.3, linestyle=':')
    ax2.legend(fontsize=12)
    ax2.set_ylim(0, 1.02)

    plt.tight_layout()

    # 关键：强制显示图片 + 保存图片
    plt.show()
    fig.savefig("figure2.png", dpi=300, bbox_inches='tight')
    print("✅ 图片已保存为：figure2.png")
    print("✅ 你可以在文件夹里直接看到！")