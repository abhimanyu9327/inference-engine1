"""Draw the README charts from results/*.json.

Run with: uv run --with matplotlib python benchmarks/plot.py
"""

import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS = Path("results")
OUT = Path("docs")
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
TEXT, MUTED = "#191919", "#666666"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": GRAY,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.titlesize": 11,
        "axes.titlecolor": TEXT,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    }
)


def load(name):
    return json.loads((RESULTS / name).read_text())


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)


def kv_cache():
    off, on = load("kv_cache_off.json")["rows"], load("kv_cache_on.json")["rows"]
    lens = [r["prompt_len"] for r in off]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for rows, color, label in [(off, ORANGE, "no cache"), (on, BLUE, "KV cache")]:
        tpot = [r["tpot_ms"] for r in rows]
        ax.plot(lens, tpot, color=color, linewidth=2, marker="o", markersize=6)
        ax.annotate(
            label,
            (lens[-1], tpot[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=TEXT,
        )
    ax.set_xticks(lens)
    ax.set_xlim(0, 1250)
    ax.set_ylim(0)
    ax.set_xlabel("prompt length (tokens)")
    ax.set_ylabel("ms per output token")
    ax.set_title("KV cache: decode cost stops growing with context (T4)")
    save(fig, "kv_cache.png")


def batching():
    result = load("batching.json")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    sizes = sorted({r["max_num_seqs"] for r in result["rows"] if r["max_num_seqs"]})
    for prompt_len, color in zip([128, 512, 1024], [BLUE, ORANGE, AQUA], strict=True):
        rows = [r for r in result["rows"] if r["prompt_len"] == prompt_len and r["max_num_seqs"]]
        values = [r["tokens_per_s"] for r in rows]
        ax.plot(range(len(sizes)), values, color=color, linewidth=2, marker="o", markersize=6)
        ax.annotate(
            f"{prompt_len}-token prompts",
            (len(sizes) - 1, values[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=TEXT,
        )
    sequential = [r["tokens_per_s"] for r in result["rows"] if r["max_num_seqs"] is None]
    ax.axhline(statistics.mean(sequential), color=GRAY, linewidth=1, linestyle="--")
    ax.annotate(
        "one request at a time",
        (1, statistics.mean(sequential)),
        xytext=(0, -14),
        textcoords="offset points",
        ha="center",
        color=MUTED,
    )
    ax.set_xticks(range(len(sizes)), [f"batch {n}" for n in sizes])
    ax.set_xlim(-0.2, len(sizes) + 0.2)
    ax.set_ylim(0)
    ax.set_ylabel("total tokens per second")
    ax.set_title("Continuous batching, 16 requests of 128 new tokens (T4)")
    save(fig, "batching.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    kv_cache()
    batching()
