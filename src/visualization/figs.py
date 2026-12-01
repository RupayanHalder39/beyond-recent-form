"""Paper figures 1-8 (source numbering; docs/FIGURES.md maps them to paper numbers). Heights are budgets in 1/100 inch; width is always 6.5 in.
Usage: python figs.py [1 2 ... 8]. Values come from frozen result files; invented examples are labelled."""
from common import *
from matplotlib.colors import LinearSegmentedColormap

sys.path[:0] = [str(ROOT / "experiments/prospective_validation/scripts"), str(ROOT / "src/features"), str(ROOT / "src/models"),
                str(ROOT / "src/analysis")]
SLATE = "#4d5468"
HEIGHT = {1: 128, 2: 216, 3: 136, 4: 112, 5: 200, 6: 184, 7: 135, 8: 184}
SCALE = {1: 1.1, 2: 1.0, 3: 1.08, 4: 1.12, 5: 1.0, 6: 1.15, 7: 1.08, 8: 1.0}   # expanded edition: more height, same data


def start(k):
    fig, o = canvas(HEIGHT[k] / 100)
    fig.set_size_inches(6.5, HEIGHT[k] * SCALE[k] / 100)   # same coordinates, type unchanged
    return fig, o


def tag(o, x, y, letter, s):
    txt(o, x, y, letter, 8.6, fontweight="bold")
    txt(o, x + 10, y, s, 7.6, fontweight="bold")


# ------------------------------------------------------------------ 1: both players in one plot
def fig1():
    a = [61, 58, 63, 59, 60, 62, 57, 61, 60, 58, 62, 59, 61, 60, 58, 62, 59, 61, 60, 42, 40, 44]
    b = [51, 48, 53, 49, 50, 52, 47, 51, 50, 48, 52, 49, 51, 50, 48, 52, 49, 51, 50, 68, 70, 66]
    al = 0.075

    def S(s):
        return dict(last5=sum(s[-5:]) / 5, ewma=sum((1 - al) ** k * v for k, v in enumerate(s[::-1])) /
                    sum((1 - al) ** k for k in range(len(s))), career=sum(s) / len(s))
    sa, sb = S(a), S(b)
    fig, o = start(1)
    ax = axes_at(fig, 26, 26, 388, 98)
    x = np.arange(1, 23)
    ax.axvspan(19.5, 22.5, color=BAND, lw=0)
    ax.plot(x, a, color=INK, lw=0.9, marker="o", ms=2.8)
    ax.plot(x, b, color=INK, lw=0.9, ls=(0, (4, 1.5)), marker="D", ms=2.6, mfc="white")
    ax.set_xlim(0.4, 22.7); ax.set_ylim(35, 80); ax.set_xticks([1, 5, 10, 15, 22]); ax.set_yticks([40, 55, 70])
    ax.tick_params(labelsize=7.0, pad=1); ax.set_xlabel("appearance", fontsize=7.0, labelpad=1); ax.set_ylabel("score", fontsize=7.0, labelpad=0)
    ax.text(1, 69.5, "● A: consistently good, then three poor", fontsize=7.2)
    ax.text(1, 37, "◇ B: ordinary, then three exceptional", fontsize=7.2)
    ax.text(21, 79.5, "last three", fontsize=6.8, ha="center", va="top", color=MUTED)
    txt(o, 428, 116, "Same history, different verdict", 7.8, fontweight="bold")
    for xx, s in [(500, "A"), (536, "B"), (566, "ranks ahead")]:
        txt(o, xx, 100, s, 7.4, fontweight="bold", ha="left" if xx == 566 else "center")
    o.plot([428, 646], [93, 93], color=INK, lw=0.8)
    for i, (k, lab, col, ls) in enumerate([("last5", "last five", PLAIN, (0, (1, 1))), ("ewma", "EWMA", EWMA, "-"), ("career", "career", SLATE, (0, (5, 2)))]):
        y = 80 - i * 22
        o.plot([428, 442], [y, y], color=col, lw=1.8, ls=ls)
        txt(o, 446, y, lab, 7.4)
        txt(o, 500, y, f"{sa[k]:.1f}", 7.8, ha="center"); txt(o, 536, y, f"{sb[k]:.1f}", 7.8, ha="center")
        v = "B" if sb[k] - sa[k] > 2 else "A" if sa[k] - sb[k] > 2 else "nearly level"
        txt(o, 566, y, v, 7.8, fontweight="bold")
    txt(o, 428, 10, "Invented scores; EWMA α = 0.075.", 6.8, color=MUTED)
    FACTS["fig1"] = dict(a=a, b=b, alpha=al, sa=sa, sb=sb)
    save(fig, "fig1")


# ------------------------------------------------------------------ 2: pizza | distributions | construction
def fig2():
    import pipeline as P
    import build_player_match_performance as S3
    fit = json.loads((E / "fitted_parameters_B_train.json").read_text())
    d0 = P.load_inputs()
    ref = d0[(d0.split == "train") & (d0.position_group == "MID") & (d0.minutes_for_scoring > 0)]
    MATCH = dict(key_passes=2, successful_through_passes=1, successful_crosses=2, assists=0, xg_assist=0.25,
                 successful_progressive_passes=7, successful_passes_to_final_third=9, new_duels_won=9, interceptions=3,
                 recoveries=7, losses=8, dangerous_own_half_losses=1, fouls=1, yellow_cards=0, red_cards=0)
    LABEL = dict(key_passes="key passes", successful_through_passes="through balls", successful_crosses="crosses", assists="assists",
                 xg_assist="xA", successful_progressive_passes="progressive", successful_passes_to_final_third="final third",
                 new_duels_won="duels won", interceptions="intercepts", recoveries="recoveries", losses="losses",
                 dangerous_own_half_losses="own-half loss", fouls="fouls", yellow_cards="yellows", red_cards="reds")
    pos, neg = S3.POSITIVE_FEATURES["MID"], S3.NEGATIVE_FEATURES["MID"]
    rows = {}
    for f in list(pos) + list(neg):
        pi = fit["prior_rate"][f]["MID"]
        qr = ((ref[f].fillna(0) + 8 * pi) / ((ref.minutes_for_scoring + 720) / 90)).to_numpy(float)
        q = (MATCH[f] + 8 * pi) / 9.0
        med, iqr = float(np.median(qr)), max(float(np.quantile(qr, .75) - np.quantile(qr, .25)), 0.1)
        pct = 100 * (np.mean(qr < q - 1e-12) + .5 * np.mean(np.abs(qr - q) <= 1e-12))
        rows[f] = dict(cat="NEGATIVE" if f in neg else S3.FEATURE_CATEGORY[f], count=MATCH[f], q=q, z=(q - med) / iqr,
                       pct=100 - pct if f in neg else pct, z_ref=(qr - med) / iqr)
    cats = {}
    for f in pos:
        cats.setdefault(S3.FEATURE_CATEGORY[f], []).append(f)
    cm = {c: float(np.mean([rows[f]["z"] for f in fs])) for c, fs in cats.items()}
    nm_ = float(np.mean([rows[f]["z"] for f in neg]))
    s = float(np.mean(list(cm.values())) - 0.5 * nm_)
    q_ = fit["scale_quantiles"]
    score = float(np.clip(50 + (s - q_["p50"]) * 25 / max(q_["p98"] - q_["p50"], q_["p50"] - q_["p02"], 0.1), 0, 100))
    fig, o = start(2)
    tag(o, 2, 209, "A", "One hypothetical midfield match")
    cx, cy, r0, r1 = 136, 104, 14, 74
    order = [f for c in ("CREATION", "POSSESSION", "DEFENDING") for f in cats[c]] + list(neg)
    n = len(order); step = 360 / n
    for lv in (25, 50, 75, 100):
        o.add_patch(Circle((cx, cy), r0 + (r1 - r0) * lv / 100, fc="none", ec=RULE if lv != 50 else MUTED, lw=0.5,
                           ls="-" if lv in (50, 100) else (0, (2, 2)), zorder=1))
    for i, f in enumerate(order):
        a1 = 90 - i * step; a0 = a1 - step; c = CAT[rows[f]["cat"]]
        o.add_patch(Wedge((cx, cy), r1, a0 + .7, a1 - .7, width=r1 - r0, fc=tint(c, .9), ec="none", zorder=0))
        rr = max(r0 + (r1 - r0) * rows[f]["pct"] / 100, r0 + 1)
        o.add_patch(Wedge((cx, cy), rr, a0 + .7, a1 - .7, width=rr - r0, fc=c, ec="white", lw=0.6, zorder=2, hatch="////" if f in neg else None))
        am = math.radians((a0 + a1) / 2); ca, sa_ = math.cos(am), math.sin(am)
        txt(o, cx + (r1 + 5) * ca, cy + (r1 + 5) * sa_, LABEL[f], 6.8,
            ha="left" if (ca > .25 or (sa_ > .9 and ca > 0)) else "right" if (ca < -.25 or (sa_ > .9 and ca < 0)) else "center",
            va="bottom" if sa_ > .75 else "top" if sa_ < -.75 else "center")
        if rows[f]["pct"] >= 30:
            vr = rr - 9
            txt(o, cx + vr * ca, cy + vr * sa_, f"{rows[f]['pct']:.0f}", 6.8, ha="center", bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none"))
    o.add_patch(Circle((cx, cy), r0, fc="white", ec=INK, lw=0.7, zorder=3))
    txt(o, cx, cy, f"{score:.1f}", 7.8, ha="center", fontweight="bold")
    for c, lab, x_, y_ in [("CREATION", "creation", 2, 15), ("POSSESSION", "possession", 2, 5), ("DEFENDING", "defending", 196, 15), ("NEGATIVE", "negative (rev.)", 196, 5)]:
        o.add_patch(Rectangle((x_, y_ - 3.5), 7, 7, fc=CAT[c], ec="white", hatch="////" if c == "NEGATIVE" else None))
        txt(o, x_ + 10, y_, lab, 6.8)
    # B distributions
    tag(o, 264, 209, "B", "Among midfielders")
    show = ["key_passes", "successful_crosses", "successful_progressive_passes", "new_duels_won", "recoveries", "losses"]
    names = ["key passes", "crosses", "progressive", "duels won", "recoveries", "losses"]
    px = lambda z: 334 + (np.clip(z, -2.5, 3.5) + 2.5) / 6 * 136
    bins = np.linspace(-2.5, 3.5, 41)
    for i, (f, nme) in enumerate(zip(show, names)):
        base = 171 - i * 28
        c = CAT[rows[f]["cat"]]
        h, _ = np.histogram(np.clip(rows[f]["z_ref"], -2.5, 3.5), bins=bins)
        h = h / h.max() * 23
        xs = px((bins[:-1] + bins[1:]) / 2)
        o.fill_between(xs, base, base + h, color=tint(c, .45), lw=0, step="mid", zorder=2)
        o.step(xs, base + h, where="mid", color=c, lw=0.6, zorder=3)
        o.plot([334, 470], [base, base], color=RULE, lw=0.5)
        o.plot([px(rows[f]["z"])] * 2, [base, base + 18], color=INK, lw=1.2, zorder=4)
        o.plot(px(rows[f]["z"]), base + 19, "v", color=INK, ms=3.8, zorder=4)
        txt(o, 264, base + 13.5, nme, 7.0, fontweight="bold")
        txt(o, 264, base + 3, f"z {sg(rows[f]['z'], 2)}", 6.8, color=MUTED)
    axis(o, px, [(-2, "−2"), (0, "0"), (2, "+2")], 25, size=6.8)
    txt(o, 292, 5, "robust z", 6.8, color=MUTED)
    # C construction, vertical
    tag(o, 482, 209, "C", "Building the score")
    steps = [("Event counts", f"{n} columns", "pitch"), ("Shrink by minutes", "Eq. (1)", "bars"), ("Robust scaling", "Eq. (4)", "bell"),
             ("Balance groups", f"Eq. (5): {sg(s, 2)}", "cat"), ("0–100 score", f"Eq. (6): {score:.1f}", "gauge")]
    for i, (a_, b_, kind) in enumerate(steps):
        y = 164 - i * 39
        box(o, 482, y, 166, 31, fc=BAND, r=4)
        ix = 488
        if kind == "pitch":
            pitch(o, ix, y + 6, 30, 19, color=MUTED, lw=0.5); ball(o, ix + 20, y + 15, 2.6)
        elif kind == "bars":
            spark(o, ix + 2, y + 6, 26, 19, [9, 4, 3, 2.6, 2.4], INK, bars=True)
        elif kind == "bell":
            spark(o, ix, y + 6, 30, 19, np.exp(-np.linspace(-2.2, 2.2, 30) ** 2), INK)
        elif kind == "cat":
            for j, c in enumerate(("CREATION", "POSSESSION", "DEFENDING")):
                o.add_patch(Rectangle((ix + 2 + j * 9, y + 6), 7, 6 + 13 * abs(cm[c]) / max(map(abs, cm.values())), fc=CAT[c], ec="none"))
        else:
            o.add_patch(Wedge((ix + 15, y + 8), 15, 0, 180, width=4.5, fc=RULE, ec="none"))
            o.add_patch(Wedge((ix + 15, y + 8), 15, 180 - 1.8 * score, 180, width=4.5, fc=INK, ec="none"))
        txt(o, 526, y + 20, a_, 7.2, fontweight="bold"); txt(o, 526, y + 9, b_, 6.8, color=MUTED)
        if i < 4:
            arrow(o, 503, y - .5, 503, y - 7.5, lw=0.8, ms=5)
    FACTS["fig2"] = dict(match=MATCH, minutes=90, position="MID", reference_n=int(len(ref)),
                         rows={f: {k: v for k, v in r.items() if k != "z_ref"} for f, r in rows.items()},
                         category_means=cm, negative_mean=nm_, composite=s, score=score)
    save(fig, "fig2")


# ------------------------------------------------------------------ 3: memory and equivalence
def fig3():
    al = float(read("alphas").query("pipeline == 'B_train'").set_index("method").alpha["conv_ewma"])
    window = int(read("selected_settings", X).set_index("method").setting["window"])
    half = math.log(.5) / math.log(1 - al)
    fig, o = start(3)
    tag(o, 2, 129, "A", "Weights after 40 matches")
    ax = axes_at(fig, 26, 22, 170, 96)
    ak = np.arange(40)
    fade = (1 - al) ** ak; fade /= fade.sum()
    for w, col, ls in [(np.full(40, 1 / 40), SLATE, (0, (5, 2))), (np.where(ak < 5, .2, 0), PLAIN, "-"),
                       (np.where(ak < window, 1 / window, 0), PLAIN, (0, (3, 1))), (fade, EWMA, "-")]:
        ax.step(ak, w, where="mid", color=col, ls=ls, lw=1.1)
    ax.set_xlim(-.5, 39.5); ax.set_ylim(-.004, .215); ax.set_xticks([0, 10, 20, 30]); ax.set_yticks([0, .1, .2])
    ax.tick_params(labelsize=6.8, pad=1); ax.set_xlabel("matches back", fontsize=6.8, labelpad=-1)
    ax.text(5, .19, "last 5", fontsize=6.8); ax.text(5.5, .095, "EWMA", fontsize=6.8)
    ax.text(18, .072, f"window {window}†", fontsize=6.8); ax.text(25, .036, "career", fontsize=6.8)
    tag(o, 210, 129, "B", "Exponential decay")
    ax = axes_at(fig, 232, 22, 144, 96)
    k = np.arange(0, 41)
    ax.plot(k, (1 - al) ** k, color=EWMA, lw=1.4)
    ax.plot([0, half, half], [.5, .5, 0], color=INK, lw=0.7, ls=":")
    ax.set_xlim(0, 40); ax.set_ylim(0, 1.05); ax.set_xticks([0, 10, 20, 30, 40]); ax.set_yticks([0, .5, 1])
    ax.tick_params(labelsize=6.8, pad=1); ax.set_xlabel("matches back k", fontsize=6.8, labelpad=-1)
    ax.text(half + 1, .55, f"half-life {half:.1f}", fontsize=6.8)
    ax.text(15, .82, "$(1-\\alpha)^k$,  $\\alpha=0.075$", fontsize=7.0)
    tag(o, 392, 129, "C", "The surprise update is smoothing")
    box(o, 394, 94, 254, 23, fc=tint(RATING, .85), ec=RATING, r=4, z=2)
    txt(o, 521, 105.5, "surprise $P-E$, with $E=L+b_p$;  $R \\leftarrow R+3w\\,(P-E)$", 7.4, ha="center")
    arrow(o, 521, 93, 521, 80, lw=0.9, ms=6); txt(o, 528, 87, "$L=50+(R-1500)/40$", 6.8)
    box(o, 394, 55, 254, 24, fc="white", ec=INK, r=4, z=2)
    txt(o, 521, 67, "$L \\leftarrow (1-\\alpha)\\,L+\\alpha\\,(P-b_p)$", 8.6, ha="center")
    for j, (lab, v) in enumerate([("under 20 min", .03), ("20–59 min", .0525), ("60+ min", .075)]):
        x = 396 + j * 87
        txt(o, x, 43, lab, 6.8, color=MUTED)
        o.add_patch(Rectangle((x, 28), v / .075 * 62, 7, fc=RATING, ec="none"))
        txt(o, x, 19, f"α = {v}", 7.0)
    txt(o, 521, 5, "holds if the expectation is linear and unclipped", 6.8, ha="center", style="italic")
    FACTS["fig3"] = dict(alpha=al, half_life=half, window=window, coefficients=[.03, .0525, .075])
    save(fig, "fig3")


# ------------------------------------------------------------------ 4: recency vs shrinkage, two panels
def fig4():
    kk = float(read("selected_settings", X).set_index("method").setting["shrunk_50"])
    al = read("alphas").query("pipeline == 'B_train'").set_index("method").alpha
    a50, ac = float(al["prior50_ewma"]), float(al["conv_ewma"])
    fig, o = start(4)
    tag(o, 2, 105, "A", "An invented newcomer")
    seq = np.array([72, 68, 70, 55, 52, 54, 49, 53, 50, 51, 52, 48], float)
    n = np.arange(1, 13)
    career = np.cumsum(seq) / n
    shr = (np.cumsum(seq) + kk * 50) / (n + kk)
    ew = np.array([np.sum((1 - ac) ** np.arange(i) * seq[:i][::-1]) / np.sum((1 - ac) ** np.arange(i)) for i in n])
    m, pri = 50.0, []
    for v in seq:
        m = (1 - a50) * m + a50 * v; pri.append(m)
    ax = axes_at(fig, 26, 23, 170, 72)
    ax.plot(n, seq, "o", ms=2.8, mfc="white", mec=INK, mew=0.8)
    for v, col, mk, ls in [(career, SLATE, "s", (0, (5, 2))), (ew, EWMA, "s", "-"), (pri, PRIOR, "D", "-."), (shr, SHRUNK, "^", "-")]:
        ax.plot(n, v, color=col, lw=1.1, ls=ls, marker=mk, ms=2.6, markevery=3)
    ax.set_xlim(.5, 12.5); ax.set_ylim(46, 75); ax.set_xticks([1, 4, 8, 12]); ax.set_yticks([50, 60, 70])
    ax.tick_params(labelsize=6.8, pad=1); ax.set_xlabel("appearance", fontsize=6.8, labelpad=-1)
    for i, (lab, col, mk) in enumerate([("○ score", INK, None), ("career", SLATE, "s"), ("EWMA", EWMA, "s"), ("shrunk†", SHRUNK, "^"), ("prior-50†", PRIOR, "D")]):
        y = 88 - i * 13
        if mk:
            o.plot(206, y, mk, color=col, ms=4)
        txt(o, 212 if mk else 202, y, lab, 6.8)
    tag(o, 262, 105, "B", "Two ingredients: fading, and a pull to a fixed value")
    txt(o, 372, 91, "no pull", 6.8, ha="center", color=MUTED); txt(o, 546, 91, "pull (weight on start or target after t matches)", 6.8, ha="center", color=MUTED)
    txt(o, 270, 62, "fade", 7.2, ha="center", rotation=90, fontweight="bold"); txt(o, 270, 22, "equal", 7.2, ha="center", rotation=90, fontweight="bold")
    cells = [(280, 44, 166, [("conventional EWMA", EWMA, "s")]),
             (452, 44, 196, [(f"prior-50†: ${1 - a50:.2f}^t$", PRIOR, "D"), ("rating, full matches: $0.925^t$", RATING, "o")]),
             (280, 4, 166, [("career average", SLATE, "s")]),
             (452, 4, 196, [(f"shrunk career†: {kk:g}/(t + {kk:g})", SHRUNK, "^"), ("toward 50 or position mean", SHRUNK, "^")])]
    for x, y, w, items in cells:
        box(o, x, y, w, 36, fc=BAND, r=4)
        for j, (lab, col, mk) in enumerate(items):
            yy = y + 18 + (len(items) - 1) * 7 - j * 14
            o.plot(x + 9, yy, mk, color=col, ms=4.6, zorder=5)
            txt(o, x + 17, yy, lab, 7.0)
    FACTS["fig4"] = dict(k=kk, alpha_prior=a50, alpha=ac, newcomer=seq.tolist(), final=dict(career=career[-1], ewma=ew[-1], prior=pri[-1], shrunk=shr[-1]))
    save(fig, "fig4")


# ------------------------------------------------------------------ 5: five phases + two clocks
def fig5():
    import datetime as dt
    c = read("cohort_counts_B")
    n_tr, n_va, n_te = (int(v) for v in c.rows[:3])
    n_ho = int(read("holdout_metrics", HO).query("horizon == 3").n.iloc[0])
    fig, o = start(5)
    W, G = 121.6, 10
    xs = [1 + i * (W + G) for i in range(5)]
    TOP, BOT = 199, 82
    for i, (x, t) in enumerate(zip(xs, ["I  DATA", "II  SCORE", "III  ESTIMATES", "IV  EVALUATION", "V  READING"])):
        box(o, x, BOT, W, TOP - BOT, fc=tint(PHASE[i], .93))
        box(o, x, TOP - 15, W, 15, fc=PHASE[i], r=4)
        txt(o, x + W / 2, TOP - 7.5, t, 7.8, ha="center", color="white", fontweight="bold")
        if i < 4:
            arrow(o, x + W - 1, 140, x + W + G + 1, 140, lw=1.3, ms=8)
    x, col = xs[0], PHASE[0]
    pitch(o, x + 10, 130, 101, 45, color=col)
    for a, b in [(22, 145), (42, 135), (46, 157), (68, 147), (88, 136), (94, 159)]:
        player(o, x + a, b - 3, 14, color=col)
    ball(o, x + 77, 150, 2.8)
    sheet(o, x + 8, 100, 30, 24, color=col, rows=3)
    txt(o, x + 43, 118, "events, minutes,", 6.8); txt(o, x + 43, 108, "position", 6.8)
    txt(o, x + W / 2, 91, "1,554 matches, 1,647 players", 6.8, ha="center")
    x, col = xs[1], PHASE[1]
    for k, (lab, kind) in enumerate([("shrink (1)", "bars"), ("scale (4)", "bell"), ("balance (5)", "cat"), ("score (6)", "gauge")]):
        y = 162 - k * 22
        if kind == "bars":
            spark(o, x + 14, y, 24, 14, [9, 4, 3, 2.6, 2.4], col, bars=True)
        elif kind == "bell":
            spark(o, x + 12, y, 28, 14, np.exp(-np.linspace(-2.2, 2.2, 30) ** 2), col)
        elif kind == "cat":
            for j, h_ in enumerate([14, 8, 11]):
                o.add_patch(Rectangle((x + 14 + j * 9, y), 7, h_, fc=[CAT["CREATION"], CAT["POSSESSION"], CAT["DEFENDING"]][j], ec="none"))
        else:
            o.add_patch(Wedge((x + 26, y + 1), 13, 0, 180, width=4, fc=RULE, ec="none"))
            o.add_patch(Wedge((x + 26, y + 1), 13, 55, 180, width=4, fc=col, ec="none"))
        txt(o, x + 48, y + 6, lab, 7.0, fontweight="bold")
        if k < 3:
            arrow(o, x + 26, y - 1.5, x + 26, y - 7, color=col, lw=0.8, ms=4.5)
    txt(o, x + W / 2, 87, "position-aware, 2023/24", 6.8, ha="center", color=MUTED)
    x = xs[2]
    k = np.arange(14)
    for i, (lab, c_, v, bars) in enumerate([("rating (7–11)", RATING, 0.9 ** k[::-1], False), ("EWMA (12)", EWMA, 0.82 ** k[::-1], False),
                                           ("prior-50 (13)†", PRIOR, 0.78 ** k[::-1], False), ("shrunk (15)†", SHRUNK, np.ones(14), True),
                                           ("windows†", PLAIN, np.r_[np.zeros(9), np.ones(5)], True), ("career, season", PLAIN, np.ones(14), True)]):
        y = 168 - i * 15.4
        spark(o, x + 8, y - 5, 30, 10, v, c_, bars=bars)
        txt(o, x + 46, y, lab, 7.0, fontweight="bold" if i < 4 else "normal")
    x, col = xs[3], PHASE[3]
    for j, (a, b, fc) in enumerate([("train", "calibrate", tint(col, .35)), ("validate", "settings", tint(col, .55)),
                                    ("test", "compare", tint(col, .75)), ("holdout", "once", "white")]):
        y = 172 - j * 16
        box(o, x + 5 + j * 7, y - 6.5, 53, 13, fc=fc, ec=col, r=2, z=2 + j)
        txt(o, x + 31.5 + j * 7, y, a, 7.0, ha="center", fontweight="bold")
        txt(o, x + 63 + j * 7, y, b, 6.8, color=MUTED)
    for j in range(3):
        arrow(o, x + 10 + j * 15, 108, x + 22 + j * 15, 108, color=col, lw=0.9, ms=4.5)
    o.plot([x + 57] * 2, [101, 115], color=INK, lw=1.8); txt(o, x + 62, 108, "purge", 6.8)
    txt(o, x + W / 2, 91, "player-clustered bootstrap", 6.8, ha="center", color=MUTED)
    x, col = xs[4], PHASE[4]
    mini = lambda v: x + 16 + (v + .15) / .3 * 90
    o.plot([mini(0)] * 2, [140, 177], color=INK, lw=0.7, ls=(0, (3, 2)))
    for j, (lo, mid, hi, cc) in enumerate([(-.076, -.02, .039, RATING), (-.107, -.058, -.009, PRIOR), (-.044, .007, .060, SHRUNK), (.050, .091, .133, PLAIN)]):
        interval(o, mini, 171 - j * 9, (mid, lo, hi), cc, ["o", "D", "^", "o"][j], lo > 0 or hi < 0, ms=3.8, cap=2)
    for j, lab in enumerate(["next-three forecast", "errors, intervals", "football reading", "limitations"]):
        y = 128 - j * 12.5
        o.add_patch(Circle((x + 14, y), 3.6, fc="none", ec=col, lw=0.9))
        o.plot([x + 12.2, x + 13.7, x + 16.6], [y, y - 1.8, y + 2], color=col, lw=0.9)
        txt(o, x + 22, y, lab, 7.0)
    # integrated timelines
    t0, t1 = dt.date(2023, 8, 1), dt.date(2026, 6, 5)
    px = lambda d: 62 + (d - t0).days / (t1 - t0).days * 584
    txt(o, 2, 66, "Matches", 7.4, fontweight="bold")
    for s, e, lab, fc, hatch in [(dt.date(2023, 8, 4), dt.date(2024, 5, 20), f"train 2023/24: {n_tr:,}", tint(PHASE[3], .45), None),
                                 (dt.date(2024, 8, 9), dt.date(2025, 5, 20), f"validation 2024/25: {n_va:,}", tint(PHASE[3], .65), None),
                                 (dt.date(2025, 8, 8), dt.date(2026, 3, 11), f"test: {n_te:,}", tint(PHASE[3], .82), None),
                                 (dt.date(2026, 3, 13), dt.date(2026, 5, 23), "", "white", "////")]:
        o.add_patch(Rectangle((px(s), 59), px(e) - px(s), 14, fc=fc, ec=INK, hatch=hatch, lw=0.6))
        if lab:
            txt(o, (px(s) + px(e)) / 2, 66, lab, 7.0, ha="center")
        o.plot([px(e)] * 2, [56, 76], color=INK, lw=1.8)
    txt(o, 636, 51, f"holdout: {n_ho:,}", 6.8, ha="right", fontweight="bold")
    txt(o, 62, 52, "heavy bar: all three target matches must fall before it", 6.8, color=MUTED)
    txt(o, 2, 31, "Analysis", 7.4, fontweight="bold"); txt(o, 2, 21, "(2026)", 6.8, color=MUTED)
    arrow(o, 62, 31, 648, 31, lw=0.9)
    for x_, d, s_, m_, f_, c_ in [(100, "16 Sep", "test seen; A chosen", "o", "white", INK), (205, "25 Nov", "training-only fit", "o", "white", INK),
                                  (306, "25 Nov", "calibration frozen", "o", "white", INK), (410, "16:33", "local lock", "s", INK, INK),
                                  (490, "later", "holdout once", "s", INK, INK), (590, "29 Nov", "post-hoc baselines†", "^", SHRUNK, SHRUNK)]:
        o.plot(x_, 31, m_, ms=5, mec=c_, mfc=f_, mew=1.0, zorder=5)
        txt(o, x_, 41, d, 6.8, ha="center", fontweight="bold", color=c_)
        txt(o, x_, 18, s_, 6.8, ha="center", color=c_)
    lock(o, 431, 41, 9)
    txt(o, 324, 5, "All analysis followed the last match. The lock is a local record: no preregistration or prospective validation.",
        6.8, ha="center", style="italic", color=MUTED)
    FACTS["fig5"] = dict(train=n_tr, validation=n_va, test=n_te, holdout=n_ho)
    save(fig, "fig5")


# ------------------------------------------------------------------ 6: one integrated table and forest
def fig6():
    M, B, con, mae = results()
    fig, o = start(6)
    o.set_ylim(-6, 178)
    for x, s, ha in [(4, "Forecast", "left"), (214, "MAE", "center"), (304, "difference [95% interval]", "center")]:
        txt(o, x, 171, s, 7.4, fontweight="bold", ha=ha)
    px = lambda v: 372 + (v + 0.175) / 0.41 * 272
    txt(o, px(-0.09), 171, "← first better", 7.0, ha="center", fontweight="bold")
    txt(o, px(0.12), 171, "second better →", 7.0, ha="center", fontweight="bold")
    o.plot([2, 648], [165, 165], color=INK, lw=0.9)
    main = [("Dynamic rating (A)", "variant_A", RATING, "o", True, False), ("Conventional EWMA (reference)", "conv_ewma", EWMA, "s", True, False),
            ("Prior-50 smoother†", "prior50_ewma", PRIOR, "D", False, False), ("Shrunken career, 50†", "shrunk_career_50", SHRUNK, "^", False, True),
            ("Shrunken career, position†", "shrunk_career_position", SHRUNK, "^", True, True), ("Tuned window, 17†", "tuned_window", PLAIN, "v", False, True),
            ("Career average", "career_to_date", PLAIN, "o", False, False), ("Last five", "last5", PLAIN, "o", False, False)]
    facts, maes = {}, {}
    txt(o, 4, 159, "EACH FORECAST MINUS THE EWMA", 6.8, color=MUTED, fontweight="bold")
    y = 149
    for lab, k, col, mk, key, post in main:
        maes[k] = mae(k)
        if key:
            o.add_patch(Rectangle((2, y - 5.6), 366, 11.2, fc=BAND, ec="none", zorder=0))
        o.add_patch(Rectangle((2, y - 5.6), 2.6, 11.2, fc=col, ec="none"))
        txt(o, 8, y, lab, 7.2, fontweight="bold" if key else "normal")
        txt(o, 214, y, f"{mae(k):.3f}", 7.2, ha="center", fontweight="bold" if key else "normal")
        if k == "conv_ewma":
            txt(o, 304, y, "—", 7.2, ha="center"); o.plot(px(0), y, mk, color=col, ms=5, zorder=5)
        else:
            d = con(k, "conv_ewma"); facts[f"{k}-conv_ewma"] = d
            txt(o, 304, y, f"{sg(d[0])} [{sg(d[1])}, {sg(d[2])}]", 7.2, ha="center")
            interval(o, px, y, d, col, mk, d[1] > 0 or d[2] < 0, ls=(0, (4, 1.2)) if post else "-", ms=4.8, cap=2.6)
        y -= 10.9
    txt(o, 4, y, "OTHER PAIRED COMPARISONS", 6.8, color=MUTED, fontweight="bold")
    y -= 10.6
    for lab, a, b, col, mk, post in [("Rating − recursive EWMA", "variant_A", "conv_ewma_recursive", RATING, "o", False),
                                     ("Rating − prior-50†", "variant_A", "prior50_ewma", RATING, "o", False),
                                     ("Shrunk position† − career", "shrunk_career_position", "career_to_date", SHRUNK, "^", True),
                                     ("Shrunk position† − prior-50†", "shrunk_career_position", "prior50_ewma", SHRUNK, "^", True)]:
        d = con(a, b); facts[f"{a}-{b}"] = d
        txt(o, 8, y, lab, 7.2); txt(o, 304, y, f"{sg(d[0])} [{sg(d[1])}, {sg(d[2])}]", 7.2, ha="center")
        interval(o, px, y, d, col, mk, d[1] > 0 or d[2] < 0, ls=(0, (4, 1.2)) if post else "-", ms=4.8, cap=2.6)
        y -= 10.9
    base = y + 5
    axis(o, px, [(-0.1, "−0.1"), (0, "0"), (0.1, "+0.1"), (0.2, "+0.2")], base, 164, size=6.8)
    txt(o, 4, base - 4, "Filled: interval excludes 0. Open: includes 0, not equivalence. Dashed: added last.", 6.8, color=MUTED)
    txt(o, 4, base - 13.5, "All test comparisons are post hoc; † chosen or added after seeing results.", 6.8, color=MUTED)
    assert base - 15 > -6, base
    FACTS["fig6"] = dict(mae=maes, contrasts=facts)
    save(fig, "fig6")


# ------------------------------------------------------------------ 7: three small multiples
def fig7():
    M, B, con, mae = results()
    AE = read("attribution_effects_B").set_index(["first", "second"])
    S = read("subgroup_bootstrap"); S = S[S.pipeline == "B_train"]
    G = read("subgroups"); G = G[G.pipeline == "B_train"]
    fig, o = start(7)
    o.set_ylim(-8, 127)
    tag(o, 2, 119, "A", "Cost of football additions")
    pa = lambda v: 108 + (v + .004) / .098 * 84
    add = [("Position offsets", (lambda r: (r.mae_diff, r.ci_lo, r.ci_hi))(AE.loc[("off1_wt0", "off0_wt0")])),
           ("Minutes weights", (lambda r: (r.mae_diff, r.ci_lo, r.ci_hi))(AE.loc[("off1_wt1", "off1_wt0")])),
           ("Opposition (B − A)", con("variant_B", "variant_A")), ("Opp. + decay (C − A)", con("variant_C", "variant_A"))]
    FA = {}
    for i, (a, d) in enumerate(add):
        y = 96 - i * 21
        txt(o, 2, y + 4.5, a, 7.0, fontweight="bold"); txt(o, 2, y - 5, sg(d[0]), 6.8, color=MUTED)
        interval(o, pa, y, d, RATING, "o", d[1] > 0 or d[2] < 0, ms=4.4, cap=2.5)
        FA[a] = d
    axis(o, pa, [(0, "0"), (.04, ".04"), (.08, ".08")], 22, 106, size=6.8)
    txt(o, 98, -2, "added test MAE (right = worse)", 6.8, ha="center", color=MUTED)
    o.plot([206, 206], [4, 122], color=RULE, lw=0.7)
    tag(o, 214, 119, "B", "By position")
    txt(o, 314, 106, "R² (rating)", 6.8, ha="center", fontweight="bold")
    txt(o, 392, 106, "EWMA − career", 6.8, ha="center", fontweight="bold")
    r2 = lambda p, m: float(G[(G.kind == "position") & (G.level == p) & (G.method == m)].R2.iloc[0])
    FB = {}
    pr = lambda v: 284 + (v + .06) / .52 * 46
    for i, (p, lab) in enumerate([("GK", "Keepers"), ("ATT", "Attack"), ("DEF", "Defence"), ("MID", "Midfield")]):
        y = 90 - i * 22
        pitch(o, 214, y - 7, 24, 14, color=MUTED, lw=0.5)
        o.add_patch(Circle(({"GK": 216.5, "DEF": 221, "MID": 226, "ATT": 232}[p], y), 2.4, fc=INK, ec="none", zorder=6))
        txt(o, 242, y, lab, 7.0, fontweight="bold" if p == "GK" else "normal")
        v = r2(p, "variant_A")
        o.add_patch(Rectangle((min(pr(0), pr(v)), y - 4), abs(pr(v) - pr(0)), 8, fc=RATING, ec="none"))
        txt(o, 345, y, f"{v:.3f}".replace("-", "−"), 7.0, ha="center")
        r = S[(S.kind == "position") & (S.level == p) & (S["first"] == "conv_ewma") & (S["second"] == "career_to_date")].iloc[0]
        txt(o, 395, y + 4.5, sg(r.mae_diff), 7.0, ha="center", fontweight="bold" if r.ci_hi < -0.01 else "normal")
        txt(o, 395, y - 5, f"[{sg(r.ci_lo)}, {sg(r.ci_hi)}]", 6.8, ha="center", color=MUTED)
        FB[p] = dict(r2_A=r2(p, "variant_A"), r2_E=r2(p, "conv_ewma"), diff=(r.mae_diff, r.ci_lo, r.ci_hi), n=int(r.n))
    o.plot([pr(0)] * 2, [16, 99], color=INK, lw=0.7)
    txt(o, 314, -2, "ΔMAE [95%], exploratory", 6.8, ha="center", color=MUTED)
    o.plot([430, 430], [4, 122], color=RULE, lw=0.7)
    tag(o, 438, 119, "C", "Across horizons")
    ax = axes_at(fig, 466, 28, 180, 72)
    hs = [1, 2, 3, 5, 7]
    FC = {}
    for a, b, col, mk, off, lab in [("conv_ewma", "career_to_date", EWMA, "s", -.12, "EWMA − career"), ("variant_A", "conv_ewma", RATING, "o", .12, "rating − EWMA")]:
        d = [con(a, b, h) for h in hs]
        x = np.arange(5) + off
        ax.errorbar(x, [v[0] for v in d], yerr=[[v[0] - v[1] for v in d], [v[2] - v[0] for v in d]], fmt="none", ecolor=col, lw=1.2, capsize=2)
        for xx, v in zip(x, d):
            ax.plot(xx, v[0], mk, ms=4, mec=col, mfc=col if (v[1] > 0 or v[2] < 0) else "white", mew=1.0)
        FC[lab] = dict(zip(map(str, hs), d))
    ax.axhline(0, color=INK, lw=0.7, ls=(0, (3, 2)))
    ax.set_xlim(-.45, 4.45); ax.set_xticks(range(5)); ax.set_xticklabels([str(h) for h in hs]); ax.set_yticks([-.1, 0])
    ax.set_ylim(-.17, .06); ax.tick_params(labelsize=6.8, pad=1); 
    o.plot(470, 106, "s", color=EWMA, ms=4); txt(o, 476, 106, "EWMA − career", 6.8)
    o.plot(562, 106, "o", color=RATING, ms=4); txt(o, 568, 106, "rating − EWMA", 6.8)
    txt(o, 556, 4, "next h appearances (cohorts differ)", 6.8, ha="center", color=MUTED)
    FD = {}
    for lv in ["0-4", "5-9", "10-14", "15-29", "30+"]:
        r = S[(S.kind == "history") & (S.level == lv) & (S["first"] == "conv_ewma") & (S["second"] == "last5")].iloc[0]
        FD[lv] = dict(diff=(r.mae_diff, r.ci_lo, r.ci_hi), n=int(r.n))
    FACTS["fig7"] = dict(additions=FA, position=FB, horizons=FC, depth=FD)
    save(fig, "fig7")


# ------------------------------------------------------------------ 8: workflow, evidence, holdout
def fig8():
    M, B, con, mae = results()
    p = pd.read_parquet(DATA / "predictions_B_train.parquet")
    t = p[(p.split == "test") & (p.end_split3 == "test") & p.y3.notna()]
    HC = read("holdout_contrasts", HO)
    fig, o = start(8)
    o.set_ylim(-2, 182)
    tag(o, 2, 175, "A", "A proposed analyst workflow (untested)")
    txt(o, 646, 175, "check minutes, role, tactics, events, ordinary variation", 6.8, ha="right", color=MUTED)
    stages = ["Match", "Player history", "Two estimates", "Disagree?", "Footage, context", "Judgement"]
    W, G = 98, 12
    c = PHASE
    for i, lab in enumerate(stages):
        x = 1 + i * (W + G)
        box(o, x, 117, W, 50, fc=tint(c[min(i, 4)], .93), ec=c[min(i, 4)], ls=(0, (3, 2)) if i >= 3 else "-", r=4)
        txt(o, x + W / 2, 124, lab, 7.2, ha="center", fontweight="bold")
        if i < 5:
            arrow(o, x + W + .5, 142, x + W + G - .5, 142, lw=1.1, ms=7)
    x = 1; pitch(o, x + 20, 134, 58, 28, color=c[0])
    for a, b in [(31, 141), (48, 151), (66, 140)]:
        player(o, x + a, b - 4, 12, color=c[0])
    ball(o, x + 56, 143, 2.2)
    x = 1 + (W + G)
    v = np.array([60, 58, 63, 59, 62, 57, 61, 60, 58, 62, 42, 40, 44], float)
    o.plot(x + 16 + np.arange(13) * 5.6, 134 + (v - 38) * 1.05, color=c[1], lw=1.0, marker="o", ms=2, zorder=4)
    x = 1 + 2 * (W + G)
    spark(o, x + 14, 135, 26, 26, [0, 0, 0, 0, 1, 1, 1], PLAIN, bars=True); spark(o, x + 56, 135, 28, 26, 0.8 ** np.arange(9)[::-1], EWMA, bars=True)
    x = 1 + 3 * (W + G)
    for yy, col, m in [(158, PLAIN, "o"), (140, EWMA, "s")]:
        o.plot([x + 20, x + 78], [yy, yy], color=RULE, lw=0.8); o.plot(x + (34 if m == "o" else 64), yy, m, color=col, ms=5.5)
    arrow(o, x + 40, 149, x + 58, 149, lw=0.8, ms=5); arrow(o, x + 58, 149, x + 40, 149, lw=0.8, ms=5)
    x = 1 + 4 * (W + G)
    screen(o, x + 24, 139, 38, 24, color=c[4])
    o.add_patch(Circle((x + 68, 146), 7, fc="none", ec=INK, lw=1.1, zorder=5)); o.plot([x + 73, x + 80], [141, 134], color=INK, lw=1.7, zorder=5)
    x = 1 + 5 * (W + G)
    player(o, x + 38, 133, 31, color=INK)
    box(o, x + 53, 142, 24, 20, fc="white", ec=INK, r=2, z=3)
    for k_ in range(3):
        o.plot([x + 56, x + 74], [158 - k_ * 5.5] * 2, color=MUTED, lw=0.7, zorder=4)
    tag(o, 2, 106, "B", "Observed v forecast (test)")
    cmap = {"conv_ewma": LinearSegmentedColormap.from_list("e", ["white", EWMA, "#0b3a66"]),
            "variant_A": LinearSegmentedColormap.from_list("r", ["white", RATING, "#0d1431"])}
    lo, hi = 30, 75
    facts = {}
    for i, (k, lab) in enumerate([("conv_ewma", "EWMA"), ("variant_A", "rating")]):
        ax = axes_at(fig, 26 + i * 116, 33, 108, 58)
        xv, yv = t[f"pred_{k}"].to_numpy(float), t.y3.to_numpy(float)
        err = float(np.mean(np.abs(yv - xv)))
        assert abs(err - mae(k)) < 1e-9
        H_, xe, ye = np.histogram2d(xv, yv, bins=40, range=[[lo, hi], [lo, hi]])
        ax.pcolormesh(xe, ye, np.log1p(H_.T), cmap=cmap[k], rasterized=True, shading="flat")
        ax.plot([lo, hi], [lo, hi], color=INK, lw=0.6, ls=(0, (3, 2)))
        edges = np.quantile(xv, np.linspace(0, 1, 11)); idx = np.clip(np.searchsorted(edges, xv, "right") - 1, 0, 9)
        mx = [xv[idx == j].mean() for j in range(10)]; my = [yv[idx == j].mean() for j in range(10)]
        ax.plot(mx, my, "o", ms=2.6, mfc="white", mec="black", mew=0.7)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_xticks([40, 60]); ax.set_yticks([40, 60] if i == 0 else [])
        ax.tick_params(labelsize=6.8, pad=1)
        ax.set_title(f"{lab}: MAE {err:.3f}", fontsize=6.8, pad=1.5)
        facts[k] = dict(mae=err, n=int(len(t)), decile_forecast=mx, decile_observed=my,
                        outside_window=float(np.mean((xv < lo) | (xv > hi) | (yv < lo) | (yv > hi))))
    txt(o, 130, 8, "forecast (x) v observed (y); ○ tenth means", 6.8, ha="center", color=MUTED)
    tag(o, 272, 106, "C", "Locked holdout contrasts (n = 1,975)")
    ph = lambda v: 520 + (v + 0.35) / 0.41 * 124
    hf = {}
    for i, (a, b, lab, verdict) in enumerate([("conv_ewma", "career_to_date", "EWMA − career", "meets rule"),
                                              ("conv_ewma", "last5", "EWMA − last five", "meets rule"),
                                              ("prior50_ewma", "conv_ewma", "Prior-50† − EWMA", "marginal, unresolved"),
                                              ("variant_A", "prior50_ewma", "Rating − prior-50†", "not confirmed")]):
        r = HC[(HC["first"] == a) & (HC["second"] == b) & (HC.role == "primary")].iloc[0]
        d = (r.mae_diff, r.ci_lo, r.ci_hi); hf[f"{a}-{b}"] = d
        y = 90.5 - i * 20
        txt(o, 276, y + 4.5, lab, 7.2, fontweight="bold"); txt(o, 276, y - 5.5, verdict, 6.8, color=MUTED)
        txt(o, 442, y, f"{sg(d[0])} [{sg(d[1])}, {sg(d[2], 4 if i == 2 else 3)}]", 6.8, ha="center")
        marg = i == 2
        o.plot([ph(d[1]), ph(d[2])], [y, y], color=INK, lw=1.5, ls=(0, (2, 1)) if marg else "-", zorder=3)
        for v_ in d[1:]:
            o.plot([ph(v_)] * 2, [y - 3.5, y + 3.5], color=INK, lw=0.9)
        o.plot(ph(d[0]), y, "D" if marg else "s", ms=5, mec=INK, mfc="#bdbfc6" if marg else INK if (d[1] > 0 or d[2] < 0) else "white", mew=1.0, zorder=5)
    axis(o, ph, [(-0.3, "−0.3"), (-0.15, "−0.15"), (0, "0")], 23, 100, size=6.8)
    txt(o, 582, 3, "negative favours the first", 6.8, ha="center", color=MUTED)
    FACTS["fig8"] = dict(test=facts, holdout=hf)
    save(fig, "fig8")


ALL = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5, 6: fig6, 7: fig7, 8: fig8}
if __name__ == "__main__":
    for k in ([int(a) for a in sys.argv[1:]] or ALL):
        ALL[k]()
