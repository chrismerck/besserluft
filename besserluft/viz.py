"""Visualization: shared-time-axis panels with past observations, forecast
bands, predicted do-nothing vs planned trajectories, actuator strips, and
occupancy/meditation shading — plus an HTML replay that scrubs "now" through
a completed run (replaying exactly what the planner believed at each point).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import psychro

COLORS = {
    "indoor": "#1f77b4",
    "outdoor": "#d62728",
    "dewpoint": "#8c564b",
    "forecast": "#d62728",
    "plan": "#2ca02c",
    "nothing": "#7f7f7f",
    "band": "#2ca02c",
    "away": "#000000",
    "meditation": "#ff7f0e",
}


def _spans(t, flag):
    """Contiguous [start, end] spans where a boolean minute series is true."""
    flag = np.asarray(flag, dtype=bool)
    if not flag.any():
        return []
    edges = np.diff(flag.astype(int))
    starts = list(np.where(edges == 1)[0] + 1)
    ends = list(np.where(edges == -1)[0] + 1)
    if flag[0]:
        starts = [0] + starts
    if flag[-1]:
        ends = ends + [len(flag) - 1]
    return [(t[s], t[e]) for s, e in zip(starts, ends)]


def _shade_occupancy(ax, log):
    for a, b in _spans(log["t"], log["home"] < 0.5):
        ax.axvspan(a, b, color=COLORS["away"], alpha=0.06, lw=0)
    for a, b in _spans(log["t"], log["meditation"] > 0.5):
        ax.axvspan(a, b, color=COLORS["meditation"], alpha=0.25, lw=0)


def _latest_plan(log, now):
    plans = [p for p in log.get("plans", []) if p.t0 <= now + 1e-9]
    return plans[-1] if plans else None


def plot_run(log, now: float | None = None, save: str | Path | None = None,
             title: str | None = None):
    """Full-run overview (now=None) or information-state view at time `now`."""
    t = log["t"]
    past = slice(None) if now is None else slice(0, int(np.searchsorted(t, now)))
    Ta = log["x_true"][:, 0]
    RH = psychro.rh_from_abs(log["x_true"][:, 2], Ta)
    C = log["x_true"][:, 4]

    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True,
                             gridspec_kw={"height_ratios": [3, 2, 2, 1.6]})
    ax_T, ax_RH, ax_C, ax_A = axes

    # --- temperature panel ---
    ax_T.axhspan(21, 25, color=COLORS["band"], alpha=0.08, lw=0)
    ax_T.plot(t[past], log["To_true"][past], color=COLORS["outdoor"], lw=1,
              alpha=0.8, label="outdoor T")
    ax_T.plot(t[past], log["Tdp_true"][past], color=COLORS["dewpoint"], lw=1,
              alpha=0.6, ls=":", label="outdoor dew point")
    ax_T.plot(t[past], Ta[past], color=COLORS["indoor"], lw=1.4, label="indoor T")
    ax_T.set_ylabel("°C")

    # --- RH panel ---
    ax_RH.axhline(50, color="k", lw=0.6, ls="--", alpha=0.5)
    ax_RH.axhline(60, color="r", lw=0.6, ls="--", alpha=0.5)
    ax_RH.plot(t[past], RH[past], color=COLORS["indoor"], lw=1.4, label="indoor RH")
    ax_RH.set_ylabel("%RH")

    # --- CO2 panel ---
    ax_C.axhline(800, color="k", lw=0.6, ls="--", alpha=0.5)
    ax_C.axhline(1200, color="r", lw=0.6, ls="--", alpha=0.5)
    ax_C.plot(t[past], C[past], color=COLORS["indoor"], lw=1.4, label="indoor CO₂")
    ax_C.set_ylabel("ppm")

    # --- forecast + predictions from `now` ---
    if now is not None:
        for ax in axes:
            ax.axvline(now, color="k", lw=1.2)
        fc = log["forecasts"].latest(now)
        m = fc.target_t >= now
        ax_T.fill_between(fc.target_t[m], fc.To_hat[m] - fc.sigma_T[m],
                          fc.To_hat[m] + fc.sigma_T[m],
                          color=COLORS["forecast"], alpha=0.15, lw=0)
        ax_T.plot(fc.target_t[m], fc.To_hat[m], color=COLORS["forecast"], lw=1,
                  ls="--", label="forecast T ±σ")
        plan = _latest_plan(log, now)
        if plan is not None:
            for pred, color, label in [
                    (plan.pred_nothing, COLORS["nothing"], "predicted (do nothing)"),
                    (plan.pred_plan, COLORS["plan"], "predicted (plan)")]:
                pT = pred[:, 0]
                pRH = psychro.rh_from_abs(pred[:, 2], pT)
                ax_T.plot(plan.traj_times, pT, color=color, lw=1.4, ls="--",
                          label=label)
                ax_RH.plot(plan.traj_times, pRH, color=color, lw=1.4, ls="--")
                ax_C.plot(plan.traj_times, pred[:, 4], color=color, lw=1.4, ls="--")

    # --- actuator strips ---
    strips = [("window", "window open", "#17becf"),
              ("fan", "AC fan (vent)", "#9467bd"),
              ("d", "AC compressor", "#1f77b4"),
              ("h", "dehumidifier", "#e377c2"),
              ("steam", "steam heat", "#d62728")]
    for i, (key, label, color) in enumerate(strips):
        series = log[key][past]
        tt = t[past]
        y0 = len(strips) - 1 - i
        on = series > 0.5
        ax_A.fill_between(tt, y0 + 0.08, y0 + 0.92, where=on, color=color,
                          alpha=0.8, lw=0, step="post")
        ax_A.text(t[0], y0 + 0.5, " " + label, va="center", fontsize=8)
    if now is not None:
        plan = _latest_plan(log, now)
        if plan is not None:  # recommended schedule as hollow strips
            from .planner import A_D, A_FAN, A_H, A_WIN
            order = [A_WIN, A_FAN, A_D, A_H]
            slot_h = plan.slot_times[1] - plan.slot_times[0]
            for i, ach in enumerate(order):
                y0 = len(strips) - 1 - i
                for s, ts in enumerate(plan.slot_times):
                    if plan.actions[s, ach]:
                        ax_A.fill_between([ts, ts + slot_h], y0 + 0.08, y0 + 0.92,
                                          color=strips[i][2], alpha=0.3, lw=0)
    ax_A.set_ylim(0, len(strips))
    ax_A.set_yticks([])
    ax_A.set_xlabel("time (hours from Monday 00:00)")

    for ax in axes:
        _shade_occupancy(ax, log)
        ax.set_xlim(t[0], t[-1])
    ax_T.legend(loc="upper right", fontsize=8, ncol=2)
    day_ticks = np.arange(0, t[-1] + 1, 24)
    ax_A.set_xticks(day_ticks)
    ax_A.set_xticklabels([["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][int(d // 24) % 7]
                          for d in day_ticks])

    if title is None:
        cfg = log.get("cfg")
        title = (f"{cfg.scenario} / {cfg.forecast_quality} forecasts / "
                 f"{cfg.controller}" if cfg else "run")
    if now is not None:
        title += f" — now = {now:.1f} h (orange = meditation, grey = away)"
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=110)
        plt.close(fig)
        return None
    return fig


def render_replay(log, outdir: str | Path, every_h: float = 2.0):
    """Render frames at successive 'now' times + an HTML page with a slider,
    replaying the information state (belief + recommendation) through the run."""
    outdir = Path(outdir)
    (outdir / "frames").mkdir(parents=True, exist_ok=True)
    t_end = log["t"][-1]
    nows = np.arange(2.0, t_end - 0.5, every_h)
    names = []
    for i, now in enumerate(nows):
        name = f"frames/frame_{i:04d}.png"
        plot_run(log, now=float(now), save=outdir / name)
        names.append(name)

    html = f"""<!doctype html>
<meta charset="utf-8"><title>besserluft replay</title>
<style>body{{font-family:sans-serif;margin:16px}}img{{max-width:100%}}</style>
<h3>Replay — scrub "now" through the run</h3>
<input type="range" id="s" min="0" max="{len(names) - 1}" value="0" style="width:80%">
<span id="lbl"></span><br>
<img id="im" src="{names[0]}">
<script>
const names = {names};
const nows = {[round(float(x), 1) for x in nows]};
const s = document.getElementById('s'), im = document.getElementById('im'),
      lbl = document.getElementById('lbl');
function upd() {{ im.src = names[s.value]; lbl.textContent = 'now = ' + nows[s.value] + ' h'; }}
s.oninput = upd; upd();
</script>
"""
    (outdir / "index.html").write_text(html)
    return outdir / "index.html"
