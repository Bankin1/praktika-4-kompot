"""Построение кривых обучения по сохранённым результатам."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

from experiment import DEFAULT_RESULTS, LABELS

COLORS = {"sarsa": "#126b65", "q-learning": "#a64c16"}


def plot(results: Path) -> Path:
    data = json.loads(results.read_text(encoding="utf-8"))
    settings = data["settings"]
    fig, (reward_axis, optimal_axis) = plt.subplots(
        2, 1, figsize=(10.2, 7.5), sharex=True,
        gridspec_kw={"height_ratios": (3, 2)},
    )
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.095, top=0.82, hspace=0.28)
    fig.text(0.12, 0.96, "Кривые обучения агента", fontsize=23, weight="bold")
    fig.text(
        0.12, 0.909,
        f"{settings['runs']} повторов на метод. Награда усреднена "
        f"по блокам до {settings['checkpoint']} эпизодов.",
        fontsize=10, color="#49515a",
    )

    for method, curve in data["curves"].items():
        color = COLORS[method]
        for axis, key, scale in (
            (reward_axis, "training_reward", 1),
            (optimal_axis, "optimal", 100),
        ):
            points = [point for point in curve if key in point]
            x = [point["episode"] for point in points]
            average = [scale * point[key] for point in points]
            low = [scale * (point[key] - point[f"{key}_std"]) for point in points]
            high = [scale * (point[key] + point[f"{key}_std"]) for point in points]
            if key == "optimal":
                low = [max(value, 0.0) for value in low]
                high = [min(value, 100.0) for value in high]
            axis.fill_between(x, low, high, color=color, alpha=0.12, linewidth=0)
            axis.plot(x, average, color=color, linewidth=1.8, label=LABELS[method])

    reward_axis.axhline(
        data["optimal_reward"], color="#626770", linestyle=(0, (4, 3)),
        linewidth=1.25, label="Точный оптимум в среднем",
    )
    reward_axis.set_ylabel("Суммарная награда\nза эпизод")
    reward_axis.set_title("Награда во время обучения", loc="left", fontsize=12, pad=9)
    reward_axis.legend(
        loc="lower right", frameon=False, ncol=3, fontsize=9, columnspacing=1.1
    )

    optimal_axis.set_ylim(-3, 103)
    optimal_axis.set_yticks([0, 25, 50, 75, 100])
    optimal_axis.set_ylabel("Оптимальных\nрешений, %")
    optimal_axis.set_title(
        "Жадная стратегия на всех начальных состояниях", loc="left", fontsize=12, pad=9
    )
    optimal_axis.set_xlabel("Число эпизодов обучения")
    optimal_axis.set_xlim(0, settings["episodes"])
    optimal_axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    optimal_axis.xaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{int(value):,}".replace(",", " "))
    )

    for axis in (reward_axis, optimal_axis):
        axis.grid(axis="y", color="#e0e4e9", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#929aa5")
        axis.tick_params(colors="#303845", length=3)
    fig.text(
        0.12, 0.87, "Полосы показывают ± одно стандартное отклонение между повторами.",
        fontsize=9, color="#49515a",
    )

    output = results.with_name("learning_curves.png")
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    arguments = parser.parse_args()
    print(f"График сохранён в {plot(arguments.results)}.")
