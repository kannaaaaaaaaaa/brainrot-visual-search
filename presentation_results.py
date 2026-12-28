"""Regenerate the numerical claims and figure types on slides 3–7.

Inputs are aggregate outputs of analyze.py and analyze_overlays.py. By default,
use the frozen aggregate references bundled here so reviewing the claims
does not require sharing raw participant data. For a full reproduction, invoke
run_all.py, which passes newly generated summaries instead.

Chart layouts are new Matplotlib equivalents of the bars in the final PDF;
the exact heatmap/scanpath artwork is created by analyze_overlays.py.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
CONDITIONS = ["Brainrot", "Neutral"]
LABELS = {"Brainrot": "Brainrot", "Neutral": "Neutral / ASMR"}
COLORS = {"Brainrot": "#C44832", "Neutral": "#167789"}
INK = "#172B35"
BG = "#F5F3ED"

def metric_rows(table, metric):
    """Strictly select the two experimental groups, in a fixed order."""
    rows = table[table.metric.eq(metric)].set_index("video_type")
    rows = rows.loc[CONDITIONS]
    assert len(rows) == 2
    return rows

def grouped_bars(ax, rows, title, ylab, digits, ymax, pct=False):
    """Plot participant-weighted paired group means, not pooled samples."""
    x = np.arange(2)
    width = .37
    for i, group in enumerate(CONDITIONS):
        r = rows.loc[group]
        vals = [r.pre_mean, r.post_mean]
        bars = ax.bar(x + (i - .5)*width, vals, width, color=COLORS[group],
                      label=LABELS[group], zorder=3)
        ax.bar_label(bars, labels=[f"{v:.{digits}f}" + ("%" if pct else "")
                                   for v in vals], padding=4, color=INK,
                     fontweight="bold", fontsize=11)
    ax.set(xticks=x, xticklabels=["Before", "After"], ylim=(0,ymax),
           ylabel=ylab)
    if title:
        ax.set_title(title, loc="left", fontweight="bold", color=INK, pad=15)
    ax.set_facecolor(BG)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CED8DA")
    ax.grid(axis="y", color="#D5DEDF")
    ax.set_axisbelow(True)
    if pct:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))

def save(fig, path, foot):
    fig.text(.02, .015, foot, color="#51636B", fontsize=8)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)

def build(eye_dir, spatial_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    eye = pd.read_csv(eye_dir / "group_summary.csv")
    spatial = pd.read_csv(spatial_dir / "paired_stage_route_summary.csv")
    maze = pd.read_csv(spatial_dir / "maze_group_summary.csv")

    time = metric_rows(eye, "timing_proxy_s")
    fix = metric_rows(eye, "mean_fixation_ms")
    rate = metric_rows(eye, "saccade_rate_proxy_hz")
    amp = metric_rows(eye, "saccade_amplitude_proxy_px")
    unreachable = metric_rows(spatial, "unreachable_region_dwell_pct")
    coverage = metric_rows(spatial, "route_cell_coverage_pct")

    # Write a machine-readable record of every main numerical claim.
    records = []
    for page, name, table, units in [
        (3,"maze_display_time",time,"s"), (4,"fixation_duration",fix,"ms"),
        (4,"estimated_saccade_rate",rate,"runs/valid gaze s"),
        (4,"saccade_amplitude_proxy",amp,"px"),
        (5,"unreachable_dwell",unreachable,"%"),
        (5,"route_cell_coverage",coverage,"%"),
    ]:
        for g, r in table.iterrows():
            n = r.get("paired_n", r.get("n_paired"))
            records.append(dict(slide=page, measure=name, group=g, n=int(n),
                pre=r.pre_mean, post=r.post_mean, post_minus_pre=r.mean_change,
                relative_change_pct=(100*r.mean_change/r.pre_mean if r.pre_mean else np.nan),
                change_ci95_halfwidth=r.get("change_ci95_halfwidth", np.nan), unit=units))
    pd.DataFrame(records).to_csv(output_dir/"slide_03_to_05_values.csv", index=False)

    # Slide 6: only compare matching maze images in the post block.
    # Find the largest absolute difference directly, not by hand-picking a maze.
    post = maze[maze.stage.eq("Post")].copy()
    wide = post.pivot(index="maze_position", columns="video_type",
                      values="mean_solution_path_dwell_pct")[CONDITIONS]
    wide["neutral_minus_brainrot_pp"] = wide.Neutral - wide.Brainrot
    wide["abs_gap_pp"] = wide.neutral_minus_brainrot_pp.abs()
    largest = int(wide.abs_gap_pp.idxmax())
    wide.to_csv(output_dir/"slide_06_post_maze_comparisons.csv")
    post.to_csv(output_dir/"slide_06_post_maze_means_and_counts.csv", index=False)

    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
                         "axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK})
    fig, ax = plt.subplots(figsize=(8.5,5))
    grouped_bars(ax,time,"Mean maze-display time","Seconds",2,12)
    ax.legend(frameon=False, loc="upper left")
    save(fig,output_dir/"slide_03_maze_display_time.png",
         "n=4 Brainrot, n=3 Neutral. Elapsed display duration, not exact reaction time.")

    fig, axes = plt.subplots(1,2,figsize=(12,5))
    grouped_bars(axes[0],fix,"Mean fixation duration","Milliseconds",0,300)
    grouped_bars(axes[1],rate,"Estimated saccade rate","Runs / valid gaze second",2,4.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",ncol=2,frameon=False)
    fig.subplots_adjust(top=.83)
    fig.tight_layout(rect=(0,.1,1,.9))
    fig.text(.02,.015,"Paired n=3 per group. Saccades estimated from sample flags; not native event measures.",fontsize=8,color="#51636B")
    fig.savefig(output_dir/"slide_04_eye_movements.png",dpi=220,bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5,5))
    grouped_bars(ax,unreachable,"Fixation dwell in regions disconnected from S",
                 "Share of in-maze non-start fixation dwell",1,16,pct=True)
    ax.legend(frameon=False,loc="upper center",ncol=2,bbox_to_anchor=(.5,1.02))
    save(fig,output_dir/"slide_05_unreachable_dwell.png",
         "Paired n=3 per group. Percentage of recorded in-maze fixation duration excluding S.")

    # A compact supporting chart documents that Maze 5 is not representative of all stimuli.
    fig, ax = plt.subplots(figsize=(8,4.7))
    xs = np.arange(len(wide))
    for i,g in enumerate(CONDITIONS):
        bars = ax.bar(xs+(i-.5)*.37,wide[g],.37,label=LABELS[g],color=COLORS[g])
        ax.bar_label(bars,labels=[f"{x:.1f}%" for x in wide[g]],padding=3,fontsize=10)
    ax.set(xticks=xs,xticklabels=[f"Maze {i}" for i in wide.index],ylim=(0,100),
           ylabel="Solution-route dwell (%)",title="Post-video maze-by-maze comparison")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(frameon=False,loc="upper right")
    save(fig,output_dir/"slide_06_route_dwell_comparison.png",
         "Only quality-passing trials, participant-weighted within each maze; group n varies.")

    b,n = CONDITIONS
    def desc(tab,g,digits=1,suffix=""):
        r=tab.loc[g]
        return f"{r.pre_mean:.{digits}f}{suffix} → {r.post_mean:.{digits}f}{suffix}"
    def gap(g,maze_position):
        row=post[(post.video_type==g)&(post.maze_position==maze_position)].iloc[0]
        return f"{row.mean_solution_path_dwell_pct:.1f}% (n={row.n_usable})"
    lines = [
        "# Presentation results: reproducible slide-level findings",
        "",
        "## Slide 3 — Maze-display time (seconds)",
        f"- Brainrot (n={int(time.loc[b,'paired_n'])}): {desc(time,b,2)} s, +{time.loc[b,'relative_change_pct']:.0f}%.",
        f"- Neutral (n={int(time.loc[n,'paired_n'])}): {desc(time,n,2)} s, +{time.loc[n,'relative_change_pct']:.0f}%.",
        "- Both groups slowed; brainrot showed a smaller descriptive increase. These are display durations, not logged reaction times.",
        "",
        "## Slide 4 — Eye movements (paired n=3/group)",
        f"- Fixation duration: Brainrot {desc(fix,b,2)} ms; Neutral {desc(fix,n,2)} ms.",
        f"- Saccade rate proxy: Brainrot {desc(rate,b,2)}; Neutral {desc(rate,n,2)} runs per valid gaze second.",
        f"- Saccade amplitude proxy change: Brainrot {amp.loc[b,'mean_change']:+.1f} px; Neutral {amp.loc[n,'mean_change']:+.1f} px.",
        "- Fixation shortening was similar, and the rate rose more for Neutral, contrary to the original prediction.",
        "",
        "## Slide 5 — Spatial search (paired n=3/group)",
        f"- Unreachable-region dwell: Brainrot {desc(unreachable,b,1,'%')} ({unreachable.loc[b,'mean_change']:+.1f} pp); Neutral {desc(unreachable,n,1,'%')} ({unreachable.loc[n,'mean_change']:+.1f} pp).",
        f"- Route-cell coverage: Brainrot {desc(coverage,b,1,'%')}; Neutral {desc(coverage,n,1,'%')}.",
        "- Less dwell in disconnected areas is consistent with more systematic exploration; elimination of wrong paths can also be useful search.",
        "",
        "## Slide 6 — Maze-specific heatmap and scanpath",
        f"- Largest absolute post-video route-dwell difference: Maze {largest}, Brainrot {gap(b,largest)} versus Neutral {gap(n,largest)}.",
        f"- Maze 4: Brainrot {gap(b,4)} versus Neutral {gap(n,4)}. The direction reverses.",
        f"- Original overlay is generated as maze_overlays/figures/maze_{largest:02d}_heatmaps_scanpaths.png by analyze_overlays.py.",
        "",
        "## Slide 7 — Takeaway",
        "The pilot suggests a smaller relative slowdown after brainrot and some evidence of more systematic exploration after neutral content. "
        "It does not establish that brainrot produced faster responses, worse accuracy, or a causal speed–accuracy trade-off. "
        "Response keys, exact RTs and survey ratings are unavailable; timing change confidence intervals span zero. "
        "Only seven people participated, pre/post stimuli differed, and gaze measures used quality-filtered paired groups.",
        "",
        "## Slides 8–10 — Future study",
        "Proposed interventions (not outputs of the analysis): larger sample, more matched and counterbalanced maze trials, control group, "
        "standardized videos, delayed follow-up blocks, and more naturalistic tasks. The final PDF proposes immediate, 5-minute and 15-minute tests."
    ]
    (output_dir/"presentation_findings.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eye-data",type=Path,default=ROOT/"reference")
    p.add_argument("--spatial-data",type=Path,default=ROOT/"reference")
    p.add_argument("--output-dir",type=Path,default=ROOT/"results"/"presentation")
    a = p.parse_args()
    build(a.eye_data,a.spatial_data,a.output_dir)

if __name__ == "__main__":
    main()
