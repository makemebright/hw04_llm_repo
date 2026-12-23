"""Построение кривой GRPO из сохранённой таблицы или журнала TRL."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MultipleLocator


def load(path):
    if path.suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    else:
        rows = [r for r in json.loads(path.read_text()) if "reward" in r]
    if [int(r["step"]) for r in rows] != list(range(1, len(rows) + 1)) or not rows:
        raise ValueError("Нужен последовательный журнал с первого шага")
    return rows


def draw(rows, dest):
    ink, gray, blue, red = "#112F46", "#476178", "#006397", "#BB4D24"
    steps = [int(x["step"]) for x in rows]
    rewards = [float(x["reward"]) for x in rows]
    clip = [float(x["completions/clipped_ratio"]) for x in rows]
    zero = [float(x["frac_reward_zero_std"]) for x in rows]
    window = 20
    def smooth(values):
        return [mean(values[i-window:i]) for i in range(window, len(values)+1)]

    plt.rcParams.update({"font.family":"DejaVu Sans", "axes.labelcolor":ink, "text.color":ink,
                         "xtick.color":gray, "ytick.color":gray, "font.size":11})
    fig, (a, b) = plt.subplots(2, 1, figsize=(11.2, 7.5), sharex=True,
                               gridspec_kw={"height_ratios":[1.45, 1]})
    fig.subplots_adjust(left=.085, right=.965, top=.80, bottom=.11, hspace=.51)
    fig.text(.085, .936, "GRPO  /  Награда и состав групп", fontsize=20, weight="bold")
    fig.text(.085, .886, f"{len(steps)} шагов  ·  2 задачи по 4 решения на шаг  ·  "
             f"средняя награда {mean(rewards):.4f}".replace(".",","), color=gray, fontsize=12)
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DCE5EC", lw=.9)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8)
        ax.set_xlim(0, max(steps))
        ax.xaxis.set_major_locator(MultipleLocator(25))
    a.set_ylim(-.03,1.03)
    a.set_yticks([0,.25,.5,.75,1], ["0","0,25","0,50","0,75","1"])
    a.plot(steps, rewards, color="#A1B8CE", lw=1.1, marker=".", markersize=3.4, label="Награда за шаг")
    a.plot(steps[window-1:], smooth(rewards), color=blue, lw=2.7, label="Средняя за последние 20 шагов")
    b.set_ylim(-.025,1.025)
    b.yaxis.set_major_locator(MultipleLocator(.25))
    b.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    b.plot(steps[window-1:], smooth(zero), color="#007B69", lw=2.4, label="Группы без разброса наград")
    b.plot(steps[window-1:], smooth(clip), color=red, lw=2.2, label="Ответы, обрезанные по длине")
    for ax in [a,b]:
        ax.legend(loc="lower left", bbox_to_anchor=(0,1.01), ncol=2, frameon=False,
                  handlelength=2.2, borderaxespad=0, columnspacing=2.2)
    b.set_xlabel("Шаг обучения", labelpad=11)
    fig.text(.965,.035,"Обе доли за последние 20 шагов",ha="right",color=gray,fontsize=9)
    dest.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest,dpi=160,facecolor="white",metadata={"Title":"GRPO · Qwen3.5-0.8B"})
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log",type=Path,default=Path("evidence/grpo_steps.csv"))
    parser.add_argument("--output",type=Path,default=Path("reward_curve.png"))
    args=parser.parse_args()
    draw(load(args.log),args.output)
