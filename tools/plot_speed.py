"""The README's speed figure, from the JSON lines that tools/speed.py writes.

One panel per task: environment steps per second against the number of
environments stepped at once, on log scales. Gymnasium keeps its best
vector mode at each size (sync or async). Also prints a Markdown table of
each side's best rate and its speed-up over Gymnasium's best.

    uv run --with matplotlib python tools/plot_speed.py speed.jsonl docs/
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

# Display names and colours: the curves figure's two slots, plus a third.
SIDES = {
    "gymnasium": "Gymnasium (C MuJoCo, CPU)",
    "gymnasium-mjx (mjx)": "gymnasium-mjx, MJX (GPU)",
    "gymnasium-mjx (warp)": "gymnasium-mjx, MuJoCo Warp (GPU)",
}
# The README's task table, simplest first.
ORDER = [
    "InvertedPendulum-v5",
    "InvertedDoublePendulum-v5",
    "Reacher-v5",
    "Swimmer-v5",
    "HalfCheetah-v5",
    "Hopper-v5",
    "Walker2d-v5",
    "Pusher-v5",
    "Ant-v5",
    "Humanoid-v5",
    "HumanoidStandup-v5",
]
COLUMNS = 4
SIZES = [1, 16, 256, 4096]
THEMES = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "muted": "#52514e",
        "grid": "#e1e0d9",
        "colors": ["#2a78d6", "#eb6834", "#1f9e6e"],
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#f0efec",
        "muted": "#c3c2b7",
        "grid": "#2c2c2a",
        "colors": ["#3987e5", "#d95926", "#2bb581"],
    },
}


def read_rates(paths: list[Path]) -> dict:
    """task -> side -> {n_envs: best steps per second}."""
    rates: dict = defaultdict(lambda: defaultdict(dict))
    for path in paths:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            side = "gymnasium" if row["side"].startswith("gymnasium (") else row["side"]
            by_size = rates[row["task"]][side]
            by_size[row["n_envs"]] = max(
                by_size.get(row["n_envs"], 0.0), row["steps_per_second"]
            )
    return rates


def figure(rates: dict, tasks: list[str], theme: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "text.color": theme["ink"]})
    columns = min(COLUMNS, len(tasks))
    rows = -(-len(tasks) // columns)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(2.8 * columns, 2.3 * rows),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    fig.patch.set_facecolor(theme["surface"])
    flat = axes.ravel()
    for ax in flat[len(tasks) :]:
        ax.set_visible(False)
    for ax, task in zip(flat[: len(tasks)], tasks, strict=True):
        ax.set_facecolor(theme["surface"])
        for color, (side, label) in zip(theme["colors"], SIDES.items(), strict=True):
            points = sorted(rates[task].get(side, {}).items())
            if points:
                sizes, values = zip(*points, strict=True)
                ax.plot(
                    sizes, values, marker="o", ms=3, lw=1.6, color=color, label=label
                )
        ax.set_xscale("log", base=2)
        ax.set_xticks(SIZES, [f"{size:,}" for size in SIZES])
        ax.minorticks_off()
        ax.tick_params(labelbottom=True)
        ax.set_yscale("log")
        ax.set_title(task, color=theme["ink"])
        ax.grid(True, which="major", color=theme["grid"], lw=0.6)
        ax.tick_params(colors=theme["muted"], which="both")
        for spine in ax.spines.values():
            spine.set_color(theme["grid"])
    fig.supxlabel("environments stepped at once", color=theme["muted"])
    fig.supylabel("environment steps per second", color=theme["muted"])
    legend = {}
    for ax in flat:
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            legend.setdefault(label, handle)
    labels = [label for label in SIDES.values() if label in legend]
    handles = [legend[label] for label in labels]
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0 + 0.1 / rows),
        labelcolor=theme["ink"],
    )
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=theme["surface"])
    plt.close(fig)


def table(rates: dict, tasks: list[str]) -> str:
    lines = [
        "| Task | Gymnasium (CPU) | MJX (GPU) | MuJoCo Warp (GPU) |",
        "|---|---|---|---|",
    ]
    for task in tasks:
        best = {side: max(rates[task].get(side, {0: 0.0}).values()) for side in SIDES}
        gym, mjx, warp = best.values()
        lines.append(
            f"| {task} | {gym:,.0f} | {mjx:,.0f} ({mjx / gym:.1f}x) |"
            f" {warp:,.0f} ({warp / gym:.0f}x) |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("rows", type=Path, nargs="+", help="speed.py JSON lines")
    parser.add_argument("out", type=Path, help="directory for speed-{light,dark}.png")
    arguments = parser.parse_args()
    rates = read_rates(arguments.rows)
    tasks = [task for task in ORDER if task in rates]
    for name, theme in THEMES.items():
        figure(rates, tasks, theme, arguments.out / f"speed-{name}.png")
    print(table(rates, tasks))


if __name__ == "__main__":
    main()
