#!/usr/bin/env python3
import math
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
from pathlib import Path

plt.rcParams.update({
    "font.size": 14, "axes.labelsize": 15, "legend.fontsize": 12,
    "xtick.labelsize": 12, "ytick.labelsize": 12,
    "mathtext.fontset": "cm", "font.family": "serif",
})

from primat import cgpp
from primat.cgpp.particles import initial as ini
from primat.cgpp.particles.modes import evolve_modes

M_CMP = 0.01
RUNS = [
    ("model1", cgpp.QuarticLinear(lam=1e-16, C1=0.2), cgpp.ParticleSpec(mass=M_CMP)),
    ("model2", cgpp.QuarticCubic(lam=1e-14, C2=1e8), cgpp.ParticleSpec(mass=M_CMP)),
    ("model3", cgpp.StarobinskyLinear(M=cgpp.Mpl * (4.0 / 3.0 * 1e-15) ** 0.5,
                                       C1=0.01),
     cgpp.ParticleSpec(mass=M_CMP)),
]

OUT = Path(__file__).resolve().parent / "cgpp_plots"
X_A = r"$a/a_i$"
X = r"$-N$"
CLOSE = (6.0, 8.0)
CLOSE_CYCLES = 30
T0 = time.perf_counter()


def a_over_ai(tau, a_i):
    return np.exp(np.asarray(tau, float)) / float(a_i)


def tex(x, nd=2):
    x = float(x)
    ax = abs(x)
    if ax == 0:
        return "0"
    if 1e-2 - 1e-12 <= ax < 100:
        s = f"{x:.{nd}f}".rstrip("0").rstrip(".")
        return s
    e = int(math.floor(math.log10(ax)))
    a = x / 10 ** e
    if abs(a - 1) < 10 ** (-nd):
        return rf"10^{{{e}}}"
    return rf"{a:.{nd}f}\times 10^{{{e}}}"


def pars(model, m_MeV=None, phi_i=None):
    lines = []
    if m_MeV is not None:
        lines.append(rf"$m={tex(m_MeV)}\,\mathrm{{MeV}}$")
    if phi_i is not None:
        sign = "+" if phi_i >= 0 else "-"
        lines.append(rf"$\phi_i={sign}{tex(abs(phi_i) / cgpp.Mpl)}\,M_{{\rm Pl}}$")
    labels = {"lam": r"\lambda", "C1": "C_1", "C2": "C_2", "alpha": r"\alpha",
              "V0": "V_0", "M": "M"}
    for name, value in getattr(model, "__dict__", {}).items():
        if (name in {"phi_i", "tau_exit", "tau_rd", "H_unit", "Mpl", "has_inflation"}
                or name.startswith("_")):
            continue
        if not isinstance(value, (int, float, np.number)):
            continue
        label = labels.get(name, rf"\mathrm{{{name}}}")
        if name == "V0":
            lines.append(rf"${label}={tex(value / cgpp.Mpl ** 4)}\,M_{{\rm Pl}}^4$")
        elif name == "M":
            lines.append(rf"${label}={tex(value / cgpp.Mpl)}\,M_{{\rm Pl}}$")
        else:
            lines.append(rf"${label}={tex(value)}$")
    return "\n".join(lines)


def cross(tau, y, level):
    d = np.asarray(y, float) - level
    i = np.where(d[:-1] * d[1:] <= 0)[0]
    if i.size == 0:
        return None
    i = int(i[0])
    return float(tau[i] if d[i + 1] == d[i] else tau[i] - d[i] * (tau[i + 1] - tau[i]) / (d[i + 1] - d[i]))


def params_box(ax, title, loc="upper left"):
    x, y, va = (0.02, 0.98, "top") if loc == "upper left" else (0.02, 0.02, "bottom")
    ax.text(x, y, title, transform=ax.transAxes, va=va, ha="left",
            fontsize=12, bbox=dict(boxstyle="round", facecolor="white", edgecolor="0.7"))


def lower_legend(leg, fig, pts=-2.0):
    dy = pts / 72.0
    shift = mtransforms.ScaledTranslation(0.0, dy, fig.dpi_scale_trans)
    for t in list(leg.get_texts()) + ([leg.get_title()] if leg.get_title() else []):
        if t is None or t.get_text() == "":
            continue
        t.set_transform(t.get_transform() + shift)


def exit_line(ax):
    ax.axvline(0.0, color="0.35", ls=":", lw=1.4)


def exit_line_a(ax, a_i):
    # a_exit = 1 in H_exit units → a/a_i = 1/a_i
    ax.axvline(1.0 / float(a_i), color="0.35", ls=":", lw=1.4)


def on_curve(ax, x, y, text, i=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y) & (y > 0)
    if not np.any(ok):
        return
    x, y = x[ok], y[ok]
    j = int(len(x) * (0.35 if i is None else (0.25 + 0.2 * i)))
    ax.text(x[j], y[j], text, fontsize=12, ha="left", va="bottom",
            color=ax.lines[-1].get_color() if ax.lines else "k")


def annotate_marks(ax, marks):
    styles = {"--": (0, (10, 3)), ":": (0, (2, 2)), "-.": (0, (6, 2, 1.5, 2))}
    items = sorted((m for m in marks if m[0] is not None), key=lambda z: z[0])
    if items:
        xmin, xmax = ax.get_xlim()
        pad = 0.05 * (xmax - xmin)
        ax.set_xlim(min(xmin, items[0][0] - pad), xmax)
    for x, text, ls, lcol, _ha in items:
        ax.axvline(x, color=lcol, ls=styles.get(ls, ls), lw=2.2)
        ax.annotate(text, xy=(x, 0.5), xycoords=("data", "axes fraction"),
                    xytext=(-4, 0), textcoords="offset points",
                    rotation=90, va="center", ha="right", fontsize=12, color="k",
                    annotation_clip=False)


def left_legend(ax, fig):
    """Place the legend with Matplotlib's overlap-aware choice."""
    leg = ax.legend(loc="best", fontsize=12, framealpha=0.92)
    lower_legend(leg, fig, -1.0)


def log_step(msg):
    print(f"{time.strftime('%H:%M:%S')}  {time.perf_counter() - T0:8.1f}s  {msg}", flush=True)


def save(fig, folder, name):
    path = folder / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    log_step(f"wrote {path.parent.name}/{name}")


KCOL = ("#4C78A8", "#d62728", "#2ca02c")
KTAG = (r"$k<k_m$", r"$k=k_m$", r"$k>k_m$")


def folder_name(label, m):
    return f"{label}_m{m:g}" if abs(m - M_CMP) > 1e-12 else label


def main(runs=None, pipeline=None):
    global T0
    T0 = time.perf_counter()
    pipeline = cgpp.run if pipeline is None else pipeline
    for label, model, part in list(RUNS) if runs is None else runs:
        m = float(part.mass)
        log_step(f"{label}: run m/H={m:g}")
        t_build = time.perf_counter()
        spec_t = {"t": time.perf_counter()}
    
        def on_k(kind, n, ntot, _spec=spec_t, _name=label):
            if n < ntot and n % 10:
                return
            now = time.perf_counter()
            log_step(f"{_name}: {kind} {n}/{ntot}  {now - _spec['t']:.1f}s")
            _spec["t"] = now
    
        try:
            out = pipeline(model, part, progress=on_k)
        except cgpp.Error as e:
            log_step(f"{label}: {e}")
            continue
        folder = OUT / folder_name(label, m)
        folder.mkdir(parents=True, exist_ok=True)
        # final background from run
        geo, bg, num = out["geometry"], out["background"], out["opts"]
        dp = out["particle"]
        sp, relic = out["occupations"], out["relic"]
        k_star, He = out["k_star"], geo.H_unit
        k_m = k_star if k_star is not None else float(np.sqrt(sp.k[0] * sp.k[-1]))
        title = pars(model, m_MeV=m * He * 1e3, phi_i=out["phi_i"])
        if out["phi_i"] is not None and callable(getattr(model, "V", None)):
            V_scale = float(model.V(out["phi_i"])) ** 0.25 / cgpp.Mpl
            log_step(f"{label}: phi_i/Mpl={out['phi_i'] / cgpp.Mpl:.3f}, "
                     f"V_i^(1/4)/Mpl={V_scale:.3e}")
        tau = geo.tau
        a_i = float(relic.a_i)
        H_i = float(geo.H_eps(math.log(a_i))[0])
        last_freeze = max(float(np.max(sp.diagnostics[f"tau_freeze_{pol}"])) for pol in cgpp.POLS)
        view_end = min(float(geo.tau_final), max(last_freeze, geo.tau_rd or 0.0) + 1.0)
        view = tau <= view_end
        tau_view = tau[view]
        log_step(f"{label}: done in {time.perf_counter() - t_build:.1f}s  "
                 f"tau=[{geo.tau_start:.2f},{geo.tau_final:.2f}] "
                 f"stop={getattr(bg, 'stop', '-')}")
        mode_nodes = np.concatenate([sp.diagnostics[f"output_nodes_{pol}"]
                                     for pol in cgpp.POLS])
        log_step(f"{label}: geometry nodes={len(geo.tau)}; spectrum mode output nodes "
                 f"{mode_nodes.min()}-{mode_nodes.max()} per mode, {mode_nodes.sum()} total")

        if hasattr(bg, "phi") and callable(getattr(model, "Gamma", None)):
            fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
            ax.plot(tau_view, bg.phi[view] / cgpp.Mpl)
            ax.plot(tau[0], bg.phi[0] / cgpp.Mpl, "o", color="C0")
            exit_line(ax)
            ax.set_xlabel(X)
            ax.set_ylabel(r"$\phi/M_{\rm Pl}$")
            params_box(ax, title)
            save(fig, folder, "phi.png")

            Gam = np.asarray(model.Gamma(bg.phi, bg.T), float)
            Gphidot2 = Gam * bg.phi_dot ** 2
            inj = 3 * Gphidot2 / (4 * bg.H * bg.rho_R)

            fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
            adda = geo.curvature(tau_view)
            (ax.semilogy if np.all(adda > 0) else ax.plot)(a_over_ai(tau_view, a_i), adda)
            ax.set_xscale("log")
            exit_line_a(ax, a_i)
            ax.set_xlabel(X_A)
            ax.set_ylabel(r"$a''/a$")
            params_box(ax, title)
            save(fig, folder, "adda.png")

            fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
            floor = float(num["injection_tol"]) * 1e-3
            sel = view & (inj > floor) & (Gphidot2 > 0)
            x_entropy = np.exp(tau[sel]) / (a_i * H_i)
            ax.semilogy(x_entropy, inj[sel], color="C0")
            ax2 = ax.twinx()
            ax2.semilogy(x_entropy, Gphidot2[sel], color="C1")
            ax.axhline(float(num["injection_tol"]), color="0.4", ls=":", lw=1.0)
            ax.text(0.99, float(num["injection_tol"]), r"$10^{-3}$", transform=ax.get_yaxis_transform(),
                    ha="right", va="bottom", fontsize=11, color="0.3")
            ax.axvline(1.0 / (a_i * H_i), color="0.35", ls=":", lw=1.4)
            ax.set_xlabel(r"$a/(a_i H_i)$")
            ax.set_ylabel(r"$\dfrac{d\ln(s_R a^3)}{d\ln a}$", color="C0")
            ax.tick_params(axis="y", colors="C0")
            ax.spines["left"].set_color("C0")
            ax2.set_ylabel(r"$\Gamma\dot\phi^2$", color="C1")
            ax2.tick_params(axis="y", colors="C1")
            ax2.spines["right"].set_color("C1")
            params_box(ax, title, loc="lower left")
            save(fig, folder, "entropy.png")

            w_bg = (bg.phi_dot ** 2 - bg.rho_phi + bg.rho_R / 3.0) / (bg.rho_phi + bg.rho_R)
            fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
            ax.plot(tau_view, bg.epsilon_H[view])
            ax.plot(tau_view, w_bg[view])
            ax.set_xlim(float(tau_view[0]), float(tau_view[-1]))
            exit_line(ax)
            ax.set_xlabel(X)
            ax.set_ylabel(r"$\epsilon_H,\ w$")
            params_box(ax, title)
            save(fig, folder, "eps_w.png")

        ks = (np.array([0.1 * k_m, k_m, 5.0 * k_m]) if k_star is not None
              else np.quantile(sp.k, [0.25, 0.5, 0.75]))
        kcol = KCOL
        ktag = KTAG if k_star is not None else (r"low $k$", r"middle $k$", r"high $k$")
        Hline, eline, exline = geo.eval(geo.tau)
        inout_tol = float(num["inout_tol"])
        # exit and first re-entry of k_m through aH; mass crossings
        aH = np.exp(geo.tau) * geo.H
        d = aH - k_m
        exits = []
        for i in range(len(d) - 1):
            if d[i] * d[i + 1] <= 0:
                exits.append(float(geo.tau[i] if d[i + 1] == d[i] else
                                   geo.tau[i] - d[i] * (geo.tau[i + 1] - geo.tau[i]) / (d[i + 1] - d[i])))
        # first aH crossing of k_m only; skip re-entry (often overlaps k_m=am)
        ref_marks = []
        if exits:
            ref_marks.append((exits[0], r"$k{=}aH$", "--", "red", "center"))
        if k_star is not None:
            ref_marks.append((float(np.log(k_m / m)), r"$k_m{=}am$", ":", "red", "center"))
        for pol in cgpp.POLS:
            out_epochs = []
            for kk in ks:
                tau0, _ = ini.start(dp, pol, float(kk), geo, num)
                if tau0 is not None:
                    tau_ad, _ = ini.find_out(dp, pol, float(kk), geo, tau0, num)
                    if tau_ad is not None:
                        out_epochs.append(float(tau_ad) + 1.0)
            tau_stop = min(float(geo.tau_final), max(out_epochs, default=float(geo.tau_final)))
            shown = geo.tau <= tau_stop
            tau_shown = geo.tau[shown]
            fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
            peak, first = inout_tol, tau_stop
            floor = inout_tol / 30.0
            for i, kk in enumerate(ks):
                A = ini.adiabaticity(dp, pol, float(kk), geo.tau, Hline, eline, exline)
                A = np.where(np.isfinite(A) & (A > 0), A, np.nan)[shown]
                vis = np.isfinite(A) & (A >= floor)
                if np.any(vis):
                    first = min(first, float(geo.tau[shown][np.flatnonzero(vis)[0]]))
                    peak = max(peak, float(np.nanmax(A)))
                ax.semilogy(tau_shown, A, color=kcol[i],
                            lw=2.2 if ktag[i] == r"$k=k_m$" else 1.3, label=ktag[i])
            lo_ad = max(float(geo.tau_start), first - 2.0)
            ax.set_xlim(lo_ad, tau_stop)
            ax.set_ylim(floor, peak * 5.0)
            exit_line(ax)
            x_lo, x_hi = ax.get_xlim()
            annotate_marks(ax, [mk for mk in ref_marks if mk[0] is not None and x_lo <= mk[0] <= x_hi])
            ax.set_xlabel(X)
            ax.set_ylabel(r"$\mathcal{A}_{\rm ad}$")
            leg = ax.legend(title=title, loc="upper right", framealpha=0.9)
            lower_legend(leg, fig, -2.0)
            save(fig, folder, f"A_ad_{pol}.png")
    
        jobs = []
        for i, kk in enumerate(ks):
            for ip, pol in enumerate(cgpp.POLS):
                tau0, st = ini.start(dp, pol, float(kk), geo, num)
                if tau0 is None:
                    log_step(f"  {pol} {ktag[i]}: {st}")
                    continue
                tau_ad, _ = ini.find_out(dp, pol, float(kk), geo, tau0, num)
                t1 = float(geo.tau_final) if tau_ad is None else min(float(geo.tau_final), float(tau_ad) + 1.0)
                log_step(f"  {pol} {ktag[i]}  tau {tau0:.3g}->{t1:.3g}")
                jobs.append(dict(i=i, pol=pol, ip=ip, k=float(kk), tau0=float(tau0),
                                 tau_ad=None if tau_ad is None else float(tau_ad),
                                 y0=ini.initial_state(dp, pol, float(kk), tau0, geo)))
        curves = []
        if jobs:
            t_mode = time.perf_counter()
            grids = []
            close_windows = {}
            for pol in cgpp.POLS:
                middle = next((jb for jb in jobs if jb["pol"] == pol and jb["i"] == 1), None)
                lo, hi = CLOSE
                if middle is not None and middle["tau_ad"] is not None:
                    hi = middle["tau_ad"]
                    lo = max(middle["tau0"], hi - (CLOSE[1] - CLOSE[0]))
                    probe = np.linspace(lo, hi, 1001)
                    H_probe, eps_probe, _ = geo.eval(probe)
                    omega2 = np.asarray(dp.omega2(pol, middle["k"], probe, H_probe, eps_probe), float)
                    cycles_per_efold = np.sqrt(np.maximum(omega2, 0.0)) / (2.0 * np.pi * np.exp(probe) * H_probe)
                    cycles = np.concatenate(([0.0], np.cumsum(
                        0.5 * (cycles_per_efold[1:] + cycles_per_efold[:-1]) * np.diff(probe))))
                    if cycles[-1] > CLOSE_CYCLES:
                        j = int(np.searchsorted(cycles, CLOSE_CYCLES))
                        hi = float(np.interp(CLOSE_CYCLES, cycles[j - 1:j + 1], probe[j - 1:j + 1]))
                close_windows[pol] = (lo, hi)
            for jb in jobs:
                t1 = float(geo.tau_final) if jb["tau_ad"] is None else min(
                    float(geo.tau_final), jb["tau_ad"] + 1.0)
                interior = geo.tau[(geo.tau > jb["tau0"]) & (geo.tau < t1)]
                lo, hi = close_windows[jb["pol"]]
                lo, hi = max(lo, jb["tau0"]), min(hi, t1)
                if hi > lo:
                    probe = np.linspace(lo, hi, 101)
                    H_probe, eps_probe, _ = geo.eval(probe)
                    omega2 = np.asarray(dp.omega2(jb["pol"], jb["k"], probe, H_probe, eps_probe), float)
                    phase_rate = np.sqrt(np.maximum(omega2, 0.0)) / (np.exp(probe) * H_probe)
                    n_close = max(2, int(np.ceil(12.0 * (hi - lo) * np.max(phase_rate) / (2.0 * np.pi))) + 1)
                    interior = np.concatenate((interior, np.linspace(lo, hi, n_close)))
                grids.append(np.unique(np.concatenate(([jb["tau0"]], interior, [t1]))))
            counts = [len(grid) for grid in grids]
            log_step(f"  integrate {len(jobs)} plot modes at "
                     f"{min(counts)}-{max(counts)} output nodes per mode")
            tau_s, y_s, ok = evolve_modes(
                geo, dp, [jb["ip"] for jb in jobs], [jb["k"] for jb in jobs],
                [jb["y0"] for jb in jobs], grids=grids,
                rtol=float(num["mode_rtol"]), atol=float(num["mode_atol"]))
            log_step(f"  modes done in {time.perf_counter() - t_mode:.1f}s")
            for j, jb in enumerate(jobs):
                if not ok[j]:
                    log_step(f"  {jb['pol']} {ktag[jb['i']]}: integration failed")
                    continue
                kk = jb["k"]
                t_mode_end = float(tau_s[j, counts[j] - 1])
                tw = geo.tau[(geo.tau >= jb["tau0"]) & (geo.tau <= t_mode_end)]
                Hw, ew, _ = geo.eval(tw)
                curves.append(dict(
                    i=jb["i"], pol=jb["pol"], tau=tau_s[j, :counts[j]],
                    amp=np.abs(y_s[j, 0, :counts[j]] + 1j * y_s[j, 1, :counts[j]]),
                    tw=tw, w2=np.asarray(dp.omega2(jb["pol"], kk, tw, Hw, ew), float) / kk ** 2,
                    aH=cross(tw, np.exp(tw) * Hw, kk), am=float(np.log(kk / m)),
                    tau_ad=jb["tau_ad"], k=kk))
    
        Alab = {"T": r"$|\mathcal{A}_k^T|\sqrt{2k}$", "L": r"$|\mathcal{A}_k^L|\sqrt{2k}$"}
        wlab = {"T": r"$\omega_T^2/k^2$", "L": r"$\omega_L^2/k^2$"}
        for pol in cgpp.POLS:
            fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
            fig2, axw = plt.subplots(figsize=(7, 4.5), layout="constrained")
            figc, axc = plt.subplots(figsize=(7, 4.5), layout="constrained")
            for cv in curves:
                if cv["pol"] != pol:
                    continue
                c = kcol[cv["i"]]
                ax.semilogy(cv["tau"], cv["amp"], color=c, label=ktag[cv["i"]])
                axc.semilogy(a_over_ai(cv["tau"], a_i), cv["amp"], color=c, label=ktag[cv["i"]])
                axw.plot(cv["tw"], cv["w2"], color=c, label=ktag[cv["i"]])
            axw.set_yscale("symlog", linthresh=1e-2)
            mid = next((cv for cv in curves if cv["pol"] == pol and abs(cv["k"] - k_m) <= 1e-8 * k_m), None)
            marks = list(ref_marks)
            if mid is not None:
                if mid["aH"] is not None:
                    marks.append((float(mid["aH"]), r"$k{=}aH$", "--", "red", "center"))
                if mid["tau_ad"] is not None:
                    marks.append((float(mid["tau_ad"]), r"$A_{\rm ad}\ll 1$", "-.", "0.25", "right"))
            # unique marks by epoch
            seen = set()
            uniq = []
            for mk in marks:
                key = (None if mk[0] is None else round(float(mk[0]), 6), mk[1])
                if key in seen:
                    continue
                seen.add(key)
                uniq.append(mk)
            marks = uniq
            marks_a = [
                (None if mk[0] is None else float(a_over_ai(mk[0], a_i)),
                 mk[1], mk[2], mk[3], mk[4])
                for mk in marks
            ]
            lo, hi = close_windows[pol]
            x_lo, x_hi = float(a_over_ai(lo, a_i)), float(a_over_ai(hi, a_i))
            axc.set_xlim(x_lo, x_hi)
            marks_c = [mk for mk in marks_a if mk[0] is not None and x_lo <= mk[0] <= x_hi]
            for axes, figp, mk in ((ax, fig, marks), (axw, fig2, marks)):
                exit_line(axes)
                annotate_marks(axes, mk)
                axes.set_xlabel(X)
                left_legend(axes, figp)
            exit_line_a(axc, a_i)
            annotate_marks(axc, marks_c)
            axc.set_xlabel(X_A)
            left_legend(axc, figc)
            ax.set_ylabel(Alab[pol])
            axc.set_ylabel(Alab[pol])
            axw.set_ylabel(wlab[pol])
            save(fig, folder, f"modes_{pol}.png")
            save(fig2, folder, f"omega_{pol}.png")
            save(figc, folder, f"close_A_{pol}.png")

        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        ax.loglog(sp.k, sp.f_T, label=r"$f_T(k)$")
        ax.loglog(sp.k, sp.f_L, label=r"$f_L(k)$")
        ax.set_xlabel(r"$k$")
        ax.set_ylabel(r"$f$")
        leg = ax.legend(title=title)
        lower_legend(leg, fig, -2.0)
        save(fig, folder, "occupation.png")

        # fluid / spectrum figures from final relic
        a_rel = relic.a_i / relic.tau
        tau_rel = np.log(a_rel)
        x_density = a_rel / a_i
        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        relic_view = tau_rel <= view_end
        ax.loglog(x_density[relic_view], relic.rho_X[relic_view],
                  label=r"$\rho_{\tilde{\gamma}}$")
        ax.loglog(x_density[relic_view], relic.P_X[relic_view],
                  label=r"$P_{\tilde{\gamma}}$")
        ax.set_xlabel(X_A)
        ax.set_ylabel(r"$\rho_{\tilde{\gamma}},\ P_{\tilde{\gamma}}$")
        leg = ax.legend(title=title)
        lower_legend(leg, fig, -2.0)
        save(fig, folder, "densities.png")

        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        ax.plot(tau_rel[relic_view], relic.w_X[relic_view])
        ax.set_xlabel(X)
        ax.set_ylabel(r"$w_{\tilde{\gamma}}$")
        params_box(ax, title)
        save(fig, folder, "eos.png")

        # Accumulate a^3 n through each momentum at a_i.
        n_spec = sp.k ** 3 * (2 * sp.f_T + sp.f_L) / (2 * np.pi ** 2)
        cumulative = np.r_[0.0, np.cumsum(
            0.5 * (n_spec[1:] + n_spec[:-1]) * np.diff(np.log(sp.k)))]
        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        ax.plot(sp.k / (a_i * H_i), cumulative / (a_i ** 3 * H_i ** 3))
        ax.set_xscale("log")
        ax.set_xlabel(r"$k/(a_i H_i)$")
        ax.set_ylabel(r"$a^3 n_{\tilde{\gamma}}/(a^3 H^3)$")
        params_box(ax, title)
        save(fig, folder, "comoving_n.png")

        # Spectrum per logarithmic k interval.
        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        ax.loglog(sp.k, n_spec)
        ax.set_xlabel(r"$k$")
        ax.set_ylabel(r"$k^3(2f_T+f_L)/2\pi^2$")
        params_box(ax, title)
        save(fig, folder, "spectra.png")

        if hasattr(bg, "entropy_density"):
            a = a_rel
            entropy_history = np.asarray(bg.entropy_density, float)
            if entropy_history.ndim == 0:
                entropy_history = np.full_like(tau, float(entropy_history))
            entropy = np.interp(np.log(a), tau, entropy_history)
            Y = relic.n_X * He ** 3 / entropy
            Ymid = float(np.median(Y))
            p = int(math.floor(math.log10(Ymid))) if Ymid > 0 else 0
            scale = 10.0 ** (-p)
            fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
            xY = a / a_i
            yY = Y * scale
            ax.plot(xY, yY, color="C0", label=r"$Y=n_{\tilde{\gamma}}/s_R$")
            ax.ticklabel_format(axis="y", useOffset=False)
            ax.set_xscale("log")
            ax.set_xlim(float(xY[0]), float(xY[-1]))
            midy = float(np.median(yY))
            half = max(0.01 * abs(midy), float(np.max(yY) - np.min(yY)) / 2.0)
            ax.set_ylim(midy - half, midy + half)
            exit_line_a(ax, a_i)
            ax.set_xlabel(X_A)
            ax.set_ylabel(rf"$Y\times 10^{{{-p}}}$")
            ax.text(0.98, 0.05, rf"$Y/Y_i={tex(float(Y[-1] / Y[0]))}$", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=12)
            leg = ax.legend(title=title, loc="best")
            lower_legend(leg, fig, -2.0)
            save(fig, folder, "yield.png")
        log_step(f"{label}: m={m * He:.3g} GeV -> {folder}")


if __name__ == "__main__":
    main()
