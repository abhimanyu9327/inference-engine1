"""Draw the README charts from results/*.json.

Run with: uv run --with matplotlib python benchmarks/plot.py
"""

import json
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


def bar_labels(ax, bars, fmt):
    for bar in bars:
        ax.annotate(
            fmt.format(bar.get_width()),
            (bar.get_width(), bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color=TEXT,
        )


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
    rows = load("batching.json")["rows"]
    names = ["generate(), one at a time", "engine, batch 1", "engine, batch 4", "engine, batch 16"]
    values = [r["tokens_per_s"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    bars = ax.barh(names[::-1], values[::-1], color=BLUE, height=0.55)
    bar_labels(ax, bars, "{:.0f} tok/s")
    ax.set_xlim(0, max(values) * 1.2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("total tokens per second, 16 requests")
    ax.set_title("Continuous batching: 12x throughput (T4)")
    save(fig, "batching.png")


def serve():
    rows = load("serve.json")["rows"]
    names = [f"{r['concurrency']} concurrent" for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    panels = [
        ("tokens_per_s", "Throughput (tok/s)", "{:.0f}"),
        ("latency_s_p50", "Time per request, p50 (s)", "{:.2f}"),
    ]
    for ax, (key, title, fmt) in zip(axes, panels, strict=True):
        values = [r[key] for r in rows]
        bars = ax.barh(names[::-1], values[::-1], color=BLUE, height=0.55)
        bar_labels(ax, bars, fmt)
        ax.set_xlim(0, max(values) * 1.3)
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
    axes[1].set_yticklabels([])
    fig.suptitle("HTTP server under load (T4)", x=0.02, ha="left", fontweight="bold", color=TEXT)
    save(fig, "serve.png")


def quant():
    rows = load("quant.json")["rows"]
    names = ["float32", "INT8 g128", "INT4 g128", "INT4 g32"]
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.8))
    panels = [
        ("memory_mib", "Memory (MiB)", "{:.0f}"),
        ("perplexity", "Perplexity (lower is better)", "{:.1f}"),
        ("tokens_per_s", "Decode speed (tok/s)", "{:.1f}"),
    ]
    for ax, (key, title, fmt) in zip(axes, panels, strict=True):
        values = [r[key] for r in rows]
        bars = ax.barh(names[::-1], values[::-1], color=BLUE, height=0.55)
        bar_labels(ax, bars, fmt)
        ax.set_xlim(0, max(values) * 1.35)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=10)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.suptitle("Weight quantization (M3 CPU)", x=0.02, ha="left", fontweight="bold", color=TEXT)
    save(fig, "quant.png")


def speculative():
    rows = load("speculative.json")["rows"]
    ks = [0, 2, 4, 6]
    labels = {
        "def fibonacci(n):": "code",
        "Write a short story about a robot.": "story",
        "The history of the printing press": "history",
    }
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.axhline(1.0, color=GRAY, linewidth=1, linestyle="--")
    for row, color in zip(rows, [BLUE, ORANGE, AQUA], strict=True):
        base = row["target_only_tokens_per_s"]
        speedup = [1.0] + [row[f"k{k}"]["tokens_per_s"] / base for k in ks[1:]]
        ax.plot(ks, speedup, color=color, linewidth=2, marker="o", markersize=6)
        ax.annotate(
            labels[row["prompt"]],
            (ks[-1], speedup[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=TEXT,
        )
    ax.set_xticks(ks, ["target only", "k=2", "k=4", "k=6"])
    ax.set_xlim(-0.3, 7)
    ax.set_ylim(0.4, 1.15)
    ax.set_ylabel("speed vs target only")
    ax.set_title("Speculative decoding, 3B target + 0.5B draft (T4)")
    save(fig, "speculative.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    kv_cache()
    batching()
    serve()
    quant()
    speculative()
