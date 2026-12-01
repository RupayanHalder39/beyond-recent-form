"""Figures 9-11: sensitivity of the score and the rating. Every value comes from results/ (2023/24 fit, 2024/25 evaluation)."""
from common import *
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

R = ROOT / "experiments" / "sensitivity" / "results"
SLATE = "#4d5468"
KS = [0, 1, 2, 4, 8, 12, 16]
LAMS = [0, .25, .5, .75, 1.0, 1.5]
POSC = {"ATT": ("attack", "#9b2d30", "^"), "DEF": ("defence", "#8a6a12", "s"), "MID": ("midfield", "#1f7a5c", "o"),
        "GK": ("keepers", "#5a4a8c", "D")}
SEQ = LinearSegmentedColormap.from_list("q", ["#f7f8fb", "#9aa6cf", "#23356E"])
DIV = LinearSegmentedColormap.from_list("d", ["#23356E", "#f4f4f4", "#C77700"])
VS = 0.9
rd = lambda n: pd.read_csv(R / f"{n}.csv")


def small(ax, xl=None, yl=None):
    ax.tick_params(labelsize=6.8, pad=1, length=2.5)
    if xl:
        ax.set_xlabel(xl, fontsize=7.0, labelpad=1)
    if yl:
        ax.set_ylabel(yl, fontsize=7.0, labelpad=1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def title(o, x, y, letter, s):
    txt(o, x, y, letter, 9, fontweight="bold")
    txt(o, x + 12, y, s, 8.0, fontweight="bold")


def contrast_panel(ax, c, key, values):
    out = {}
    for name, col, mk, off, lab in [("conv_ewma - last5", PLAIN, "o", -.18, "EWMA − last five"),
                                    ("conv_ewma - career_to_date", EWMA, "s", 0, "EWMA − career"),
                                    ("variant_A - conv_ewma", RATING, "D", .18, "rating − EWMA")]:
        d = c[c.contrast == name].set_index(key).loc[values]
        x = np.arange(len(values)) + off
        ax.errorbar(x, d["diff"], yerr=[d["diff"] - d.lo, d.hi - d["diff"]], fmt="none", ecolor=col, lw=1.1, capsize=1.8)
        for xx, (_, r) in zip(x, d.iterrows()):
            ax.plot(xx, r["diff"], mk, ms=4, mec=col, mfc=col if (r.lo > 0 or r.hi < 0) else "white", mew=1.0, zorder=5)
        ax.plot([], [], mk, color=col, ms=4, label=lab)
        out[name] = d[["diff", "lo", "hi"]].to_dict("index")
    ax.axhline(0, color=INK, lw=.7, ls=(0, (3, 2)))
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels([f"{v:g}" for v in values])
    return out


def heat(ax, M, rows, cols, fmt, cmap, norm=None, ref=None, marks=None, vmin=None, vmax=None):
    im = ax.imshow(M, cmap=cmap, norm=norm, aspect="auto", vmin=vmin, vmax=vmax)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            r, g, b, _ = im.cmap(im.norm(M[i, j]))
            col = "white" if .3 * r + .59 * g + .11 * b < .5 else INK
            s = fmt(M[i, j]) + ("•" if marks is not None and marks[i, j] else "")
            ax.text(j, i, s, ha="center", va="center", fontsize=6.8, color=col)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    ax.tick_params(labelsize=6.8, length=0, pad=2)
    for s in ax.spines.values():
        s.set_visible(False)
    if ref:
        ax.add_patch(Rectangle((ref[1] - .48, ref[0] - .46), .96, .92, fc="none", ec=INK, lw=1.8))


def fig9():
    ks = rd("kl_score"); rk = rd("kl_ranking"); m = rd("kl_metrics"); c = rd("kl_contrasts"); ek = rd("empirical_k")
    smp = pd.read_parquet(R / "kl_score_sample.parquet")
    H = 640
    fig, o = canvas(H / 100)
    fig.set_size_inches(6.5, H * VS / 100)   # same coordinates and type, less height
    cols = {0: "#C77700", 1: "#d9a24a", 2: "#7fb2d9", 4: "#1E88C8", 8: "#23356E", 12: "#4d5468", 16: "#8c8c91"}
    # A weight curves
    title(o, 2, H - 10, "A", "What k does: weight on a match's own rate")
    ax = axes_at(fig, 30, H - 190, 272, 160)
    mm = np.linspace(1, 100, 200)
    for k in KS:
        w = mm / (mm + 90 * k)
        ax.plot(mm, 100 * w, color=cols[k], lw=2.0 if k == 8 else 1.1)
        ax.text(101, 100 * w[-1] + {8: 2.5, 12: -1.5, 16: -5.5}.get(k, 0), f"k={k}", fontsize=6.8, va="center", color=INK, fontweight="bold" if k == 8 else "normal")
    ax.axvline(90, color=RULE, lw=.7)
    ax.set_xlim(0, 114); ax.set_ylim(0, 106); small(ax, "minutes played m", "weight m/(m + 90k), %")
    ax.annotate(f"90 min at k=8: {100 / 9:.0f}%", (90, 100 / 9), (40, 33), fontsize=7.0, arrowprops=dict(arrowstyle="-", lw=.6))
    # B data implied k
    title(o, 336, H - 10, "B", "Strength implied by 2023/24 counts")
    ax = axes_at(fig, 386, H - 190, 258, 160)
    e = ek[ek.level == "match"].copy()
    order = ["ATT", "DEF", "MID", "GK"]
    cap = 400
    rng = np.random.default_rng(1)
    for i, g in enumerate(order):
        v = e[e.group == g].k.to_numpy(float)
        x = np.where(np.isfinite(v) & (v < cap), np.clip(v, .08, cap), cap * 2.2)
        ax.scatter(x, i + rng.uniform(-.24, .24, len(v)), s=16, marker=POSC[g][2], c=POSC[g][1], alpha=.85, lw=0)
    ax.set_xscale("log"); ax.set_xlim(.07, 1500)
    ax.axvline(8, color=RATING, lw=1.4); ax.text(9.5, 3.48, "k = 8", fontsize=7.0, color=RATING, fontweight="bold")
    med = float(e.k.median()); ax.axvline(med, color=INK, lw=.8, ls=":")
    ax.text(med / 1.25, -.52, f"median {med:.1f}", fontsize=6.8, ha="right", va="center")
    ax.axvline(cap * 1.3, color=RULE, lw=.7)
    ax.set_xticks([.1, 1, 10, 100, cap * 2.2]); ax.set_xticklabels(["0.1", "1", "10", "100", "none"]); ax.minorticks_off()
    ax.set_yticks(range(4)); ax.set_yticklabels([POSC[g][0] for g in order]); ax.set_ylim(-.8, 3.8)
    small(ax, "k, 90-minute units (one point per position and count column)")
    # C distributions
    title(o, 2, H - 224, "C", "Score distributions")
    ax = axes_at(fig, 30, H - 398, 176, 154)
    bins = np.linspace(20, 85, 90)
    for k, ls in [(0, "-"), (2, (0, (2, 1))), (8, "-"), (16, (0, (5, 2)))]:
        h, _ = np.histogram(smp[smp.k == k].score, bins=bins, density=True)
        ax.plot((bins[:-1] + bins[1:]) / 2, h, color=cols[k], ls=ls, lw=1.6 if k == 8 else 1.0, label=f"k={k}")
    ax.set_xlim(20, 85); ax.set_yticks([]); ax.legend(fontsize=6.8, frameon=False, loc="upper right", handlelength=1.6)
    small(ax, "score, 2024/25")
    # D similarity
    title(o, 224, H - 224, "D", "Agreement with k = 8")
    ax = axes_at(fig, 252, H - 398, 168, 154)
    x = np.arange(len(KS))
    a = ks[(ks["lambda"] == .5) & (ks.group == "ALL")].set_index("k").loc[KS]
    b = rk[(rk["lambda"] == .5) & (rk.group == "ALL")].set_index("k").loc[KS]
    for v, col, mk, lab in [(a.spearman_ref, RATING, "o", "match scores, rank corr."), (b.spearman, EWMA, "s", "player means, rank corr."),
                            (b.top_fifth_overlap, PRIOR, "D", "top-fifth overlap")]:
        ax.plot(x, v, color=col, marker=mk, ms=3.8, lw=1.2, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([str(k) for k in KS]); ax.set_ylim(0, 1.05)
    ax.legend(fontsize=6.8, frameon=False, loc="lower right", handlelength=1.6)
    small(ax, "k")
    # E predictability
    title(o, 438, H - 224, "E", "Predictability rises with k")
    ax = axes_at(fig, 468, H - 398, 176, 154)
    mm_ = m[(m["lambda"] == .5) & (m.group == "ALL")]
    for meth, col, mk, lab in [("conv_ewma", EWMA, "s", "EWMA"), ("variant_A", RATING, "o", "rating"), ("last5", PLAIN, "v", "last five")]:
        v = mm_[mm_.method == meth].set_index("k").loc[KS].R2
        ax.plot(x, v, color=col, marker=mk, ms=3.8, lw=1.2, label=lab)
    ax.axhline(0, color=RULE, lw=.7)
    ax.set_xticks(x); ax.set_xticklabels([str(k) for k in KS])
    ax.legend(fontsize=6.8, frameon=False, loc="upper left", handlelength=1.6)
    small(ax, "k", "R² for next-three mean")
    # F contrasts
    title(o, 2, H - 434, "F", "Comparisons made within each score definition (MAE difference, 95% interval; negative favours the first)")
    ax = axes_at(fig, 36, 30, 608, 152)
    q = c[(c["lambda"] == .5) & (c.coefficients == "reselected")]
    f = contrast_panel(ax, q, "k", KS)
    ax.legend(fontsize=7.0, frameon=False, loc="lower left", ncol=3, handlelength=1.2)
    ax.set_ylim(-.26, .12)
    small(ax, "k (each k defines a different target: compare signs and intervals, not error levels)", "points")
    FACTS["fig9"] = dict(median_k=med, contrasts=f, similarity=a.spearman_ref.to_dict(), ranking=b.spearman.to_dict())
    save(fig, "fig9")


def fig10():
    ks = rd("kl_score"); rk = rd("kl_ranking"); c = rd("kl_contrasts"); pt = rd("kl_parts"); m = rd("kl_metrics")
    H = 640
    fig, o = canvas(H / 100)
    fig.set_size_inches(6.5, H * VS / 100)   # same coordinates and type, less height
    x = np.arange(len(LAMS))
    xt = [f"{v:g}" for v in LAMS]

    def lines(letter, ttl, px, py, w, h, data, yl, ylim=None):
        title(o, px - 28, py + h + 18, letter, ttl)
        ax = axes_at(fig, px, py, w, h)
        for g, (lab, col, mk) in POSC.items():
            ax.plot(x, data(g), color=col, marker=mk, ms=3.8, lw=1.2, label=lab)
        ax.axvline(2, color=RULE, lw=5, zorder=0)
        ax.set_xticks(x); ax.set_xticklabels(xt)
        if ylim:
            ax.set_ylim(*ylim)
        small(ax, "negative-event weight λ", yl)
        return ax

    ax = lines("A", "Share of composite variance", 30, H - 190, 176, 150,
               lambda g: pt[(pt.k == 8) & (pt.group == g)].set_index("lambda").loc[LAMS].var_share_negative, "negative term, share")
    ax.legend(fontsize=6.8, frameon=False, loc="upper left", handlelength=1.5)
    lines("B", "Player ranking v. λ = 0.5", 252, H - 190, 168, 150,
          lambda g: rk[(rk.k == 8) & (rk.group == g)].set_index("lambda").loc[LAMS].spearman, "rank correlation", (.6, 1.02))
    lines("C", "Top fifth retained", 468, H - 190, 176, 150,
          lambda g: rk[(rk.k == 8) & (rk.group == g)].set_index("lambda").loc[LAMS].top_fifth_overlap, "share of top fifth", (.6, 1.02))
    lines("D", "Score spread", 30, H - 404, 176, 150,
          lambda g: ks[(ks.k == 8) & (ks.group == g)].set_index("lambda").loc[LAMS].sd, "standard deviation")
    title(o, 224, H - 236, "E", "Predictability")
    ax = axes_at(fig, 252, H - 404, 168, 150)
    mm_ = m[(m.k == 8) & (m.group == "ALL")]
    for meth, col, mk, lab in [("conv_ewma", EWMA, "s", "EWMA"), ("variant_A", RATING, "o", "rating"), ("career_to_date", SLATE, "D", "career")]:
        ax.plot(x, mm_[mm_.method == meth].set_index("lambda").loc[LAMS].R2, color=col, marker=mk, ms=3.8, lw=1.2, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(xt); ax.axvline(2, color=RULE, lw=5, zorder=0)
    ax.legend(fontsize=6.8, frameon=False, loc="lower left", handlelength=1.5)
    small(ax, "λ", "R² for next-three mean")
    title(o, 440, H - 236, "F", "Rating − EWMA, k × λ")
    q = c[(c.contrast == "variant_A - conv_ewma") & (c.coefficients == "reselected")]
    M = q.pivot(index="k", columns="lambda", values="diff").loc[KS, LAMS].to_numpy()
    sig = ((q.pivot(index="k", columns="lambda", values="lo") > 0) | (q.pivot(index="k", columns="lambda", values="hi") < 0)).loc[KS, LAMS].to_numpy()
    ax = axes_at(fig, 468, H - 404, 178, 150)
    heat(ax, M, [str(k) for k in KS], xt, lambda v: "0" if abs(v) < .005 else f"{100 * v:+.0f}".replace("-", "−"), DIV, TwoSlopeNorm(0, -.09, .09), ref=(4, 2), marks=sig)
    txt(o, 646, H - 424, "k (rows), λ; hundredths; • excludes 0", 6.8, ha="right", color=MUTED)
    title(o, 2, H - 456, "G", "Within-definition comparisons at k = 8 (MAE difference, 95% interval)")
    ax = axes_at(fig, 36, 30, 608, 128)
    q = c[(c.k == 8) & (c.coefficients == "reselected")]
    f = contrast_panel(ax, q, "lambda", LAMS)
    ax.legend(fontsize=7.0, frameon=False, loc="upper left", ncol=3, handlelength=1.2)
    ax.set_ylim(-.24, .13)
    small(ax, "λ (shaded in A, B and E: the value used in the paper, 0.5)", "points")
    FACTS["fig10"] = dict(contrasts=f)
    save(fig, "fig10")


def fig11():
    f = rd("fixed_target"); a = rd("alpha_curves")
    H = 620
    fig, o = canvas(H / 100)
    fig.set_size_inches(6.5, H * VS / 100)   # same coordinates and type, less height
    alphas = [.025, .05, .075, .10, .15, .20]
    profs = ["(1, 1, 1)", "(0.7, 0.85, 1)", "(0.4, 0.7, 1)", "(0.2, 0.6, 1)"]
    g = f[f.block == "alpha_weights"]
    M = g.pivot(index="weights", columns="alpha", values="MAE").loc[profs, alphas].to_numpy()
    title(o, 2, H - 10, "A", "Step size α = K/s and playing-time weights (MAE)")
    ax = axes_at(fig, 74, H - 156, 316, 122)
    heat(ax, M, ["none", "0.7/.85/1", "0.4/.7/1", "0.2/.6/1"], [f"{v:g}" for v in alphas], lambda v: f"{v:.3f}", SEQ.reversed(), ref=(2, 2))
    ax.set_xlabel("α", fontsize=7.0, labelpad=1)
    title(o, 418, H - 10, "B", "Smoothing coefficient curves")
    ax = axes_at(fig, 448, H - 156, 196, 122)
    for name, col, lab in [("conv_ewma", EWMA, "EWMA"), ("prior50_ewma", PRIOR, "prior-50")]:
        d = a[a.method == name]
        ax.plot(d.alpha, d.validation_mae, color=col, lw=1.3, label=lab)
        i = d.validation_mae.idxmin(); ax.plot(d.alpha[i], d.validation_mae[i], "o", ms=4, color=col)
    ax.set_xlim(0, .4); ax.set_ylim(4.08, 4.36)
    ax.legend(fontsize=6.8, frameon=False, loc="upper center")
    small(ax, "coefficient", "MAE")

    def response(letter, ttl, px, py, w, h, d, key, ref, xl, color):
        title(o, px - 30, py + h + 16, letter, ttl)
        ax = axes_at(fig, px, py, w, h)
        ax.errorbar(d[key], d.diff_ref, yerr=[d.diff_ref - d.ref_lo, d.ref_hi - d.diff_ref], color=color, lw=1.3, capsize=2, marker="o", ms=3.8)
        ax.axhline(0, color=INK, lw=.7, ls=(0, (3, 2)))
        ax.plot(ref, 0, "s", ms=7, mfc="none", mec=INK, mew=1.4)
        ax.set_xticks(list(d[key]))
        ax.set_xticklabels([f"{v:g}" for v in d[key]])
        small(ax, xl, "MAE change")
        return ax

    response("C", "Opposition coefficient γ", 32, H - 346, 178, 130, f[f.block == "opposition"], "gamma", .03 * 0, "γ (rating B uses 0.03)", RATING)
    response("D", "Initial state", 256, H - 346, 162, 130, f[f.block == "initial_state"], "init", 50, "start, score units (before offset)", RATING)
    title(o, 436, H - 200, "E", "Team Elo settings")
    t = f[f.block == "team_elo"]
    M = t.pivot(index="elo_k", columns="home", values="diff_ref").loc[[10, 20, 40], [0, 60, 100]].to_numpy()
    ax = axes_at(fig, 478, H - 346, 166, 130)
    heat(ax, M, ["K=10", "K=20", "K=40"], ["0", "60", "100"], lambda v: f"+{v:.3f}", SEQ, ref=(1, 1), vmin=0, vmax=.2)
    ax.set_xlabel("home advantage (MAE added, γ = 0.03)", fontsize=7.0, labelpad=1)
    title(o, 2, H - 396, "F", "History decay without opposition (MAE change)")
    h = f[f.block == "history_no_opposition"]
    floors, m0s = [.2, .4, .7, 1.0], [5, 15, 30]
    M = h.pivot(index="floor", columns="m0", values="diff_ref").loc[floors, m0s].to_numpy()
    sig = ((h.pivot(index="floor", columns="m0", values="ref_lo") > 0) | (h.pivot(index="floor", columns="m0", values="ref_hi") < 0)).loc[floors, m0s].to_numpy()
    M = np.where(np.abs(M) < 5e-5, 0, M)
    ax = axes_at(fig, 74, 36, 232, 156)
    heat(ax, M, ["floor 0.2", "floor 0.4", "floor 0.7", "no decay"], ["$M_0$=5", "$M_0$=15", "$M_0$=30"],
         lambda v: "0" if v == 0 else sg(v), DIV, TwoSlopeNorm(0, -.05, .05), marks=sig, ref=None)
    ax.set_xlabel("• interval excludes 0", fontsize=7.0, labelpad=1)
    title(o, 336, H - 396, "G", "Calibration of the rating")
    cal = f[f.block == "calibration"].set_index("calibration")
    names = [("linear 2023/24", "linear fit on 2023/24 (used)"), ("none (state + offset)", "no fit: state + position offset"),
             ("none (state)", "no fit: state only")]
    px_ = lambda v: 520 + (v + .012) / .054 * 120
    for i, (k, lab) in enumerate(names):
        y = 160 - i * 40
        r = cal.loc[k]
        txt(o, 336, y + 6, lab, 7.0, fontweight="bold" if i == 0 else "normal")
        txt(o, 336, y - 6, f"MAE {r.MAE:.3f}", 6.8, color=MUTED)
        interval(o, px_, y, (r.diff_ref, r.ref_lo, r.ref_hi), RATING, "o", r.ref_lo > 0 or r.ref_hi < 0, ms=4.6)
    axis(o, px_, [(0, "0"), (.02, "+.02"), (.04, "+.04")], 54, 176, size=6.8)
    FACTS["fig11"] = dict(rows=len(f))
    save(fig, "fig11")


for k in ([int(a) for a in sys.argv[1:]] or [9, 10, 11]):
    {9: fig9, 10: fig10, 11: fig11}[k]()
