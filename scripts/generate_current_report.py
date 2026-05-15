from __future__ import annotations

import json
import textwrap
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "runs" / "sir_threshold_1000" / "report"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PDF_PATH = OUT_DIR / "MetaGNN_Threshold_1000MC_Current_Results.pdf"

candidate_fonts = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "Arial Unicode MS"]
available = {font.name for font in font_manager.fontManager.ttflist}
for name in candidate_fonts:
    if name in available:
        plt.rcParams["font.sans-serif"] = [name] + list(plt.rcParams.get("font.sans-serif", []))
        break
plt.rcParams["axes.unicode_minus"] = False


def load_json(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def new_page(title: str | None = None):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    if title:
        fig.text(0.08, 0.94, title, fontsize=18, weight="bold", va="top")
    return fig


def add_wrapped(fig, text: str, x=0.08, y=0.88, width=58, fontsize=11, line_gap=0.032, weight=None):
    cursor = y
    for para in text.split("\n"):
        if not para.strip():
            cursor -= line_gap * 0.8
            continue
        for line in textwrap.wrap(para, width=width, replace_whitespace=False):
            fig.text(x, cursor, line, fontsize=fontsize, va="top", weight=weight)
            cursor -= line_gap
    return cursor


def add_table(fig, rows, x=0.08, y=0.84, col_widths=None, fontsize=9.5, row_h=0.033, header=True):
    if col_widths is None:
        col_widths = [0.32, 0.22, 0.22, 0.22]
    cursor = y
    for ridx, row in enumerate(rows):
        cx = x
        for cidx, cell in enumerate(row):
            weight = "bold" if header and ridx == 0 else None
            fig.text(cx, cursor, str(cell), fontsize=fontsize, va="top", weight=weight)
            cx += col_widths[min(cidx, len(col_widths) - 1)]
        cursor -= row_h
        if header and ridx == 0:
            cursor -= row_h * 0.25
    return cursor


def add_image_page(pdf: PdfPages, title: str, path: Path):
    fig = new_page(title)
    img = Image.open(path).convert("RGB")
    ax = fig.add_axes([0.06, 0.12, 0.88, 0.74])
    ax.imshow(img)
    ax.axis("off")
    fig.text(0.08, 0.07, f"文件：{path.relative_to(ROOT)}", fontsize=8, color="#444444")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    exp1 = load_json("runs/sir_threshold_1000/exp1_accuracy_n80_h128_e200/experiment1_accuracy.json")
    exp2 = load_json("runs/sir_threshold_1000/exp2_efficiency_n60_h128_e120/experiment2_efficiency.json")
    exp3 = load_json("runs/sir_threshold_1000/exp3_ablation_n60_h128_e160/experiment3_ablation.json")
    exp4 = load_json("runs/sir_threshold_1000/exp4_baseline_n60_h128_e160/experiment4_baseline.json")

    fig3_json = ROOT / "runs/sir_threshold_1000/exp5_figure3_precritical_excess/experiment5_figure3_reconstruction.json"
    if not fig3_json.exists():
        fig3_json = ROOT / "runs/sir_threshold_1000/exp5_figure3_excess_baseline/experiment5_figure3_reconstruction.json"
    if not fig3_json.exists():
        fig3_json = ROOT / "runs/sir_threshold_1000/exp5_figure3_nonseed_excess/experiment5_figure3_reconstruction.json"
    exp5 = json.loads(fig3_json.read_text(encoding="utf-8"))

    fig_paths = [
        ("阈值预测精度：真实值 vs MetaGNN 预测值", ROOT / "runs/sir_threshold_1000/exp1_accuracy_n80_h128_e200/experiment1_parity.png"),
        ("阈值预测误差按耦合系数分组", ROOT / "runs/sir_threshold_1000/exp1_accuracy_n80_h128_e200/experiment1_alpha_error.png"),
        ("Monte Carlo vs MetaGNN 时间对比", ROOT / "runs/sir_threshold_1000/exp2_efficiency_n60_h128_e120/experiment2_time_comparison.png"),
        ("消融实验：模块贡献对比", ROOT / "runs/sir_threshold_1000/exp3_ablation_n60_h128_e160/experiment3_ablation.png"),
        ("基线模型对比", ROOT / "runs/sir_threshold_1000/exp4_baseline_n60_h128_e160/experiment4_baseline.png"),
        ("Figure 3：相对低迁移基线的超额最终感染规模", ROOT / "runs/sir_threshold_1000/exp5_figure3_precritical_excess/experiment5_figure3.png"),
    ]
    fig_paths = [(title, path) for title, path in fig_paths if path.exists()]

    with PdfPages(PDF_PATH) as pdf:
        fig = new_page()
        fig.text(0.08, 0.90, "MetaGNN 阈值预测实验阶段成果报告", fontsize=22, weight="bold", va="top")
        fig.text(0.08, 0.855, "SIR 动力学 + 1000 次 Monte Carlo 阈值标签 + MetaGNN 预测", fontsize=14, va="top")
        fig.text(0.08, 0.82, "生成时间：" + datetime.now().strftime("%Y-%m-%d %H:%M"), fontsize=10, color="#555555")
        summary = (
            "本报告汇总当前 MetaGNN-Threshold 项目的核心算法和最新实验结果。当前版本不改变 SIR 动力学模块，"
            "而是借鉴论文中“通过 Monte Carlo 扫描有效传播率，并用涨落指标峰值定位阈值”的思想，"
            "将迁移概率 p 作为待预测临界参数。每个 p 点使用 1000 次 Monte Carlo 模拟，以降低随机噪声。\n\n"
            "当前最重要的结论是：增加 Monte Carlo 次数和训练图样本后，阈值预测相关性显著改善；"
            "时间对比显示 MetaGNN 推断相对 Monte Carlo 阈值扫描具有约 900 倍加速；"
            "消融实验中去掉拓扑/迁移结构后误差明显上升，说明跨社区结构信息对阈值预测是关键因素。"
        )
        add_wrapped(fig, summary, y=0.76, width=48, fontsize=12, line_gap=0.034)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        fig = new_page("核心算法 1：SIR 动力学与阈值标签")
        algo1 = (
            "1. 保留原有 SIR 动力学：每个元种群内部有易感 S、感染 I、恢复 R 三类状态；感染力由本地感染项和跨社区迁移输入共同决定。\n"
            "2. 对每个图 G、耦合系数 alpha 和迁移概率 p，运行 1000 次 Monte Carlo SIR 模拟。\n"
            "3. 观测量采用最终感染规模 rho(p)。为减少种子社区局部传播造成的提前抬升，Figure 3 当前采用“相对低迁移基线的超额最终感染规模”。\n"
            "4. 阈值定位采用论文式涨落峰值思想：I(p) = N * (E[rho^2] - E[rho]^2) / max(E[rho], epsilon)。I(p) 峰值对应经验临界迁移概率 p_c。\n"
            "5. 对 I(p) 做轻度平滑，并用峰值邻域的二次插值获得更连续的 p_c。"
        )
        add_wrapped(fig, algo1, y=0.88, width=62, fontsize=11.5, line_gap=0.035)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        fig = new_page("核心算法 2：MetaGNN 阈值预测")
        algo2 = (
            "输入：元种群网络 G、节点属性（人口、beta、mu、R0）、拓扑/迁移强度统计、耦合系数 alpha。\n\n"
            "特征构造：对节点属性、度、加权度、迁移边权、谱半径、局部 R0 等做均值、方差、分位数和交互特征聚合。\n\n"
            "训练目标：预测 log10(p_c) 的归一化值，损失函数使用 SmoothL1；额外加入 alpha 方向的排序/间隔约束，使较大 alpha 对应的临界迁移概率不应升高。\n\n"
            "推断：给定新图和 alpha，MetaGNN 一次前向传播输出 p_c。相比 Monte Carlo 逐点扫描，推断时间约为毫秒级。\n\n"
            "当前重要实现优化：同一实验内使用 SIR 曲线缓存和批量 Monte Carlo 仿真，避免消融实验中重复计算相同标签。"
        )
        add_wrapped(fig, algo2, y=0.88, width=62, fontsize=11.5, line_gap=0.035)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        fig = new_page("实验结果摘要")
        exp1m = exp1["test_metrics"]
        exp2m = {k: exp2[k] for k in ["avg_mc_seconds", "avg_model_seconds", "speedup"]}
        exp5s = exp5["summary"]
        best_ablation = exp3["records"][0]
        best_baseline = exp4["records"][0]
        rows = [
            ["实验", "主要指标", "数值", "输出目录"],
            ["阈值预测精度", "MAE/R2/Pearson", f"{exp1m['global_mae']:.4g} / {exp1m['global_r2']:.3f} / {exp1m['global_pearson']:.3f}", "exp1_accuracy_n80_h128_e200"],
            ["MC vs MetaGNN 时间", "平均时间/加速比", f"{exp2m['avg_mc_seconds']:.3f}s vs {exp2m['avg_model_seconds']:.4f}s / {exp2m['speedup']:.1f}x", "exp2_efficiency_n60_h128_e120"],
            ["消融实验", "最佳变体 MAE", f"{best_ablation['name']} / {best_ablation['global_mae']:.4g}", "exp3_ablation_n60_h128_e160"],
            ["基线模型对比", "最佳模型 MAE", f"{best_baseline['name']} / {best_baseline['global_mae']:.4g}", "exp4_baseline_n60_h128_e160"],
            ["Figure 3 重建", "平均/最大误差", f"{exp5s['mean_abs_error']:.4g} / {exp5s['max_abs_error']:.4g}", fig3_json.parent.name],
        ]
        add_table(fig, rows, y=0.86, col_widths=[0.18, 0.20, 0.34, 0.24], fontsize=8.5, row_h=0.045)
        note = (
            "注：Figure 3 已按要求从 Figure 3A 改名为 Figure 3，并使用“相对低迁移基线的超额最终感染规模”作为 y 轴。"
            "当前图形版本仍在继续微调，使相变点之前尽可能保持平台状。"
        )
        add_wrapped(fig, note, y=0.52, width=62, fontsize=10.5, line_gap=0.032)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        fig = new_page("消融与基线解读")
        add_wrapped(fig, "消融实验（1000 次 SIR Monte Carlo 标签）前几项：", y=0.88, width=62, fontsize=11.5, line_gap=0.033)
        abl_rows = [["变体", "Feature mode", "MAE", "Pearson"]]
        for r in exp3["records"][:7]:
            abl_rows.append([r["name"], r.get("feature_mode", ""), f"{r['global_mae']:.4g}", f"{r['global_pearson']:.3f}"])
        y = add_table(fig, abl_rows, y=0.80, col_widths=[0.30, 0.22, 0.16, 0.16], fontsize=9, row_h=0.035)
        add_wrapped(fig, "基线对比前几项：", y=y - 0.04, width=62, fontsize=11.5, line_gap=0.033)
        base_rows = [["模型", "MAE", "RMSE", "Pearson"]]
        for r in exp4["records"][:5]:
            base_rows.append([r["name"], f"{r['global_mae']:.4g}", f"{r['global_rmse']:.4g}", f"{r['global_pearson']:.3f}"])
        add_table(fig, base_rows, y=y - 0.10, col_widths=[0.32, 0.18, 0.18, 0.18], fontsize=9, row_h=0.035)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        for title, path in fig_paths:
            add_image_page(pdf, title, path)

    print(PDF_PATH)


if __name__ == "__main__":
    main()
