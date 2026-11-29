"""Original S1 firing-rate figure, rendered from the verified Development CSV caches."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import argparse


def generate(data_dir, output):
    """Reconstruct the Figure 2 cache from the archived Development partition."""
    from dynamo import science, workflow

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    workflow.verify_data(Path(data_dir))
    _, development, _ = workflow.package()
    entries = list(development.values())
    signals = science.load_signals(Path(data_dir), entries)
    units, sessions = [], []
    for session, monkey in enumerate(("C", "C", "H", "H")):
        selected = [entry for entry in entries if entry.session == session]
        counts = np.concatenate([signals[entry][0] for entry in selected])
        rates = counts.sum(axis=0, dtype=np.float64) / (len(selected) * 0.6)
        q1, median, q3 = np.quantile(rates, [0.25, 0.5, 0.75])
        units.extend((session + 1, index, rate) for index, rate in enumerate(rates, 1))
        sessions.append((session + 1, monkey, len(rates), len(selected), q1, median, q3, rates.max()))
    for name, columns, rows in (
        ("per_unit_firing_rates.csv", ("session", "unit_index", "mean_rate_hz"), units),
        ("session_firing_rate_summary.csv",
         ("session", "monkey", "units", "development_epochs", "q1_hz", "median_hz", "q3_hz", "max_hz"), sessions),
    ):
        with (output / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(columns)
            writer.writerows(rows)
    plot(output, output)


def plot(cache_dir, output):
    def rows(name):
        with (cache_dir/name).open(newline="",encoding="utf8") as f:
            return list(csv.DictReader(f))
    sums=[{k:(v if k=="monkey" else int(v) if k in ("session","units","development_epochs") else float(v)) for k,v in r.items()} for r in rows("session_firing_rate_summary.csv")]
    units=[dict(session=int(r["session"]),mean_rate_hz=float(r["mean_rate_hz"])) for r in rows("per_unit_firing_rates.csv")]
    assert len(units)==173 and sum(r["development_epochs"] for r in sums)==2422
    for s in sums:
        x=[u["mean_rate_hz"] for u in units if u["session"]==s["session"]]
        assert len(x)==s["units"]
        np.testing.assert_array_equal(np.quantile(x,[.25,.5,.75]),[s["q1_hz"],s["median_hz"],s["q3_hz"]])
        assert max(x)==s["max_hz"]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9,
                         "svg.fonttype": "none", "pdf.fonttype": 42}):
        _render(sums, units, output)


def _render(sums, units, output):
    fig,ax=plt.subplots(figsize=(7.05,3.45))
    xmax=max(r["max_hz"] for r in sums)
    for r in sums:
        y=5-r["session"]
        x=sorted(u["mean_rate_hz"] for u in units if u["session"]==r["session"])
        lanes=np.array([0,1,-1,2,-2,3,-3,4,-4,5,-5,6,-6])
        last=np.full(len(lanes),-np.inf)
        offset=[]
        for point in x:
            free=np.flatnonzero(point-last>xmax*.014)
            lane=int(free[0]) if len(free) else int(last.argmin())
            last[lane]=point;offset.append(lanes[lane]*.045)
        color={"C":"#246385","H":"#a35427"}[r["monkey"]]
        ax.scatter(x,y+np.array(offset),s=16,color=color,alpha=.8,edgecolors="white",linewidths=.32,zorder=3)
        ax.plot([r["q1_hz"],r["q3_hz"]],[y-.35]*2,color="#242b32",lw=2.3,solid_capstyle="butt")
        ax.plot([r["median_hz"]]*2,[y-.41,y-.29],color="#242b32",lw=1.5)
    ax.set_yticks([4,3,2,1],[f"Session {r['session']}  |  Monkey {r['monkey']}\n{r['units']} units" for r in sums])
    ax.set(xlim=(-xmax*.015,xmax*1.05),ylim=(.45,4.5),xlabel="Mean firing rate (Hz)")
    ax.tick_params(axis="x", labelsize=11.5, pad=4)
    ax.xaxis.label.set_size(12)
    ax.tick_params(axis="y",length=0,pad=8)
    ax.spines[["top","left","right"]].set_visible(False)
    ax.spines["bottom"].set_color("#a7b0ba")
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#e5eaf0")
    fig.subplots_adjust(left=.225,right=.97,bottom=.23,top=.96)
    for ext in ("pdf","png"):
        fig.savefig(output/f"s1_unit_firing_rates.{ext}",dpi=400,facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache-dir", type=Path)
    source.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.data_dir:
        generate(args.data_dir, args.output)
    else:
        plot(args.cache_dir, args.output)
