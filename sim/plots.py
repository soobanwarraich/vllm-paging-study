"""Static (PNG) figures. Style: white surface, thin lines, recessive grid, fixed
categorical colours per entity (never per rank), direct labels + legend.
Every figure carries a provenance banner when the data is synthetic or the step
model is uncalibrated, so the picture itself says it is not a result."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
# categorical slots 1-5 of the validated default palette (light mode), fixed per entity
COL = {"paged": "#257de0", "orca_oracle": "#f47230", "orca_pow2": "#00b894",
       "orca_max": "#f2a600", "static_max": "#ee7fac"}
LABEL = {"paged": "paged (vLLM-style)", "orca_oracle": "Orca-Oracle (sim)", "orca_pow2": "Orca-Pow2 (sim)",
         "orca_max": "Orca-Max (sim)", "static_max": "static batching (sim)"}
COMP = {"actual": ("#257de0", "token states"), "reservation": ("#f47230", "reservation"),
        "internal": ("#00b894", "internal fragmentation"), "free": ("#f2a600", "free / external frag.")}


def _banner(fig, prov):
    msgs = []
    if prov.get("synthetic"):
        msgs.append("SYNTHETIC WORKLOAD")
    if not prov.get("step_model_calibrated"):
        msgs.append("UNCALIBRATED STEP-TIME MODEL")
    if msgs:
        fig.text(0.5, 0.995, " + ".join(msgs) + " - pipeline demo, NOT a result", ha="center", va="top",
                 fontsize=9, color="#b42318", fontweight="bold")


def _style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.title.set_color(INK)


def _save(fig, path, prov):
    _banner(fig, prov)
    fig.patch.set_facecolor(SURF)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)


def latency_vs_rate(rows, thr, title, path, prov):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    _style(ax)
    pols = [p for p in COL if any(r["policy"] == p for r in rows)]
    for p in pols:
        rs = sorted((r["rate"], r["norm_latency"]) for r in rows if r["policy"] == p)
        ax.plot(*zip(*rs), color=COL[p], lw=2, marker="o", ms=4, label=LABEL[p])
    ax.axhline(thr, color=INK2, lw=1, ls="--")
    ax.text(ax.get_xlim()[0], thr, f" threshold {thr:g} s/token (assumed)", color=INK2, fontsize=7, va="bottom")
    ax.set_ylim(0, thr * 3)
    ax.set_xlabel("request rate (req/s)")
    ax.set_ylabel("mean normalized latency (s/token)")
    ax.set_title(title, fontsize=10, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    _save(fig, path, prov)


def bars(rows, key, title, ylabel, path, prov):
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    _style(ax)
    rows = [r for r in rows if r["policy"] in COL]
    rows.sort(key=lambda r: list(COL).index(r["policy"]))
    for i, r in enumerate(rows):
        ax.bar(i, r[key], width=0.5, color=COL[r["policy"]])
        ax.text(i, r[key], f"{r[key]:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([LABEL[r["policy"]].replace(" (", "\n(") for r in rows], fontsize=7)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10, loc="left")
    _save(fig, path, prov)


def waste(rows, title, path, prov):
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    _style(ax)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.grid(axis="y", visible=False)
    for i, r in enumerate(rows):
        left = 0.0
        for k, (c, name) in COMP.items():
            v = (r.get(k) or 0.0) * 100
            ax.barh(i, v, left=left, height=0.55, color=c, edgecolor=SURF, linewidth=2,
                    label=name if i == 0 else None)
            if v >= 6:
                ax.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=7, color=INK)
            left += v
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([LABEL[r["policy"]] for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of KV-cache capacity (time-weighted, only while requests were queued)")
    ax.set_title(title, fontsize=10, loc="left")
    ax.legend(fontsize=7, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    _save(fig, path, prov)


def sharing(rows, title, path, prov):
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    _style(ax)
    names = sorted({r["workload"] for r in rows})
    ns = sorted({r["n"] for r in rows})
    cols = ["#257de0", "#f47230"]
    w = 0.36
    for j, nm in enumerate(names):
        for i, n in enumerate(ns):
            v = next(r["savings"] for r in rows if r["workload"] == nm and r["n"] == n) * 100
            ax.bar(i + (j - 0.5) * (w + 0.04), v, width=w, color=cols[j], label=nm if i == 0 else None)
            ax.text(i + (j - 0.5) * (w + 0.04), v, f"{v:.0f}%", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(range(len(ns)))
    ax.set_xticklabels([f"{n} samples" for n in ns])
    ax.set_ylabel("memory saved by sharing (%)")
    ax.set_title(title, fontsize=10, loc="left")
    ax.legend(fontsize=7, frameon=False)
    _save(fig, path, prov)


def block_sweep(rows, title, path, prov):
    fig, axs = plt.subplots(1, 2, figsize=(8.0, 3.2))
    for ax in axs:
        _style(ax)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("block size (tokens)")
    rows = sorted(rows, key=lambda r: r["block_size"])
    x = [r["block_size"] for r in rows]
    axs[0].plot(x, [r["norm_latency"] for r in rows], color=COL["paged"], lw=2, marker="o", ms=4)
    axs[0].set_ylabel("mean normalized latency (s/token)")
    axs[1].plot(x, [(r.get("internal_frac") or 0) * 100 for r in rows], color=COL["paged"], lw=2, marker="o", ms=4)
    axs[1].set_ylabel("internal fragmentation (% of capacity)")
    axs[0].set_title(title, fontsize=10, loc="left")
    _save(fig, path, prov)


def swap_recompute(micro, e2e, title, path, prov):
    fig, axs = plt.subplots(1, 2, figsize=(8.0, 3.2))
    for ax in axs:
        _style(ax)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("block size (tokens)")
    x = [m["block_size"] for m in micro]
    axs[0].plot(x, [m["swap_s"] * 1e3 for m in micro], color="#257de0", lw=2, marker="o", ms=4, label="swap (modelled)")
    axs[0].plot(x, [m["recompute_s"] * 1e3 for m in micro], color="#f47230", lw=2, marker="o", ms=4, label="recompute (modelled)")
    axs[0].set_ylabel("cost of one preemption, 512-token context (ms)")
    axs[0].set_yscale("log")
    axs[0].legend(fontsize=7, frameon=False)
    for mode, c in (("swap", "#257de0"), ("recompute", "#f47230")):
        rs = sorted((r["block_size"], r["norm_latency"]) for r in e2e if r["mode"] == mode)
        axs[1].plot(*zip(*rs), color=c, lw=2, marker="o", ms=4, label=mode)
    axs[1].set_ylabel("mean normalized latency (s/token)")
    axs[1].legend(fontsize=7, frameon=False)
    axs[0].set_title(title, fontsize=10, loc="left")
    _save(fig, path, prov)
