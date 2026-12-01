"""Figure 12: three rule-selected real players (anonymous) and the population they come from."""
from common import *
from matplotlib.lines import Line2D

R = ROOT / "experiments" / "sensitivity" / "results"
SLATE = "#4d5468"
STYLE = [("fc_variant_A", "rating", RATING, "-", 1.5), ("fc_conv_ewma", "EWMA", EWMA, (0, (4, 1.2)), 1.3),
         ("fc_career_to_date", "career", SLATE, (0, (1, 1)), 1.4), ("fc_last5", "last five", PLAIN, "-", 1.0),
         ("fc_prior50_ewma", "prior-50", PRIOR, "-.", 1.0), ("fc_shrunk_position", "shrunk", SHRUNK, "-", .8)]
POS = {"DEF": "defender", "MID": "midfielder", "ATT": "attacker"}


def main():
    s = pd.read_csv(R / "case_series.csv")
    m = pd.read_csv(R / "case_summary.csv").set_index("player")
    al = pd.read_csv(R / "case_all_players.csv")
    pop = pd.read_csv(R / "case_population.csv").iloc[0]
    H = 780
    fig, o = canvas(H / 100)
    fig.set_size_inches(6.5, H * .9 / 100)
    handles = [Line2D([], [], ls="", marker="o", mfc=INK, mec=INK, ms=4, label="score in a match"),
               Line2D([], [], color=RATING, lw=1.0, ls=(0, (2, 1)), label="raw rating state (score units)"),
               Line2D([], [], ls="", marker="s", mfc="white", mec=INK, ms=4.5, label="observed next-three mean (target)")]
    handles += [Line2D([], [], color=c, ls=ls, lw=w, label=f"{n} forecast") for _, n, c, ls, w in STYLE]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=7.4, frameon=False, bbox_to_anchor=(.5, 1.0),
               columnspacing=1.2, handlelength=2.2)
    facts = {}
    for row, lab in enumerate("ABC"):
        e = m.loc[lab]
        d = s[s.player == lab]
        top = H - 66 - row * 185
        what = {"A": "10th", "B": "50th", "C": "90th"}[lab]
        txt(o, 2, top, f"Player {lab}: {POS[e.position]}, {what} percentile of rating error minus last-five error "
            f"({sg(e.diff_A_minus_last5, 2)})", 8.6, fontweight="bold")
        # history
        ax = axes_at(fig, 30, top - 119, 232, 98)
        mins = axes_at(fig, 30, top - 151, 232, 24)
        x = d.appearance.to_numpy()
        ev = d.evaluated.to_numpy()
        first = int(x[(d.split == "test").to_numpy()][0])
        for a in (ax, mins):
            a.axvspan(first - .5, x[-1] + .5, color=BAND, lw=0)
            a.set_xlim(.3, x[-1] + .7)
        ax.scatter(x, d.score, s=5 + d.minutes / 7, c=INK, alpha=.62, lw=0, zorder=3)
        ax.plot(x, 50 + (d.rating_raw - 1500) / 40, color=RATING, lw=1.0, ls=(0, (2, 1)))
        lo, hi = np.floor(d.score.min() / 5) * 5, np.ceil(d.score.max() / 5) * 5
        ax.set_ylim(lo, hi + 4)
        ax.text(first, hi + 3.4, " test season", fontsize=6.8, color=MUTED, va="top")
        ax.tick_params(labelsize=6.8, pad=1, labelbottom=False)
        ax.set_ylabel("score", fontsize=6.8, labelpad=1)
        mins.bar(x, d.minutes, color=MUTED, width=.8)
        mins.set_ylim(0, 105); mins.set_yticks([0, 90]); mins.tick_params(labelsize=6.8, pad=1)
        mins.set_ylabel("min.", fontsize=6.8, labelpad=1)
        # evaluated appearances on the forecast scale
        q = d[ev].reset_index(drop=True)
        xx = np.arange(1, len(q) + 1)
        ax2 = axes_at(fig, 300, top - 138, 230, 110)
        ax2.plot(xx, q.target_next3, "s", ms=3.6, mfc="white", mec=INK, mew=.8, zorder=5)
        for col, n, c, ls, w in STYLE:
            ax2.plot(xx, q[col], color=c, ls=ls, lw=w)
        ax2.tick_params(labelsize=6.8, pad=1)
        ax2.set_xlim(.3, len(q) + .7)
        txt(o, 300, top - 16, "Forecasts at each evaluated appearance", 7.0, color=MUTED)
        # errors
        txt(o, 548, top - 20, "MAE, this player", 7.2, fontweight="bold")
        vals = [("rating", "MAE_variant_A", RATING), ("EWMA", "MAE_conv_ewma", EWMA), ("prior-50", "MAE_prior50_ewma", PRIOR),
                ("shrunk", "MAE_shrunk_position", SHRUNK), ("career", "MAE_career_to_date", SLATE), ("last five", "MAE_last5", PLAIN)]
        best = min(e[v] for _, v, _ in vals)
        for j, (n, v, c) in enumerate(vals):
            y = top - 36 - j * 15
            o.add_patch(Rectangle((548, y - 4), 3, 8, fc=c, ec="none"))
            txt(o, 555, y, n, 7.2)
            txt(o, 646, y, f"{e[v]:.2f}", 7.4, ha="right", fontweight="bold" if e[v] == best else "normal")
        txt(o, 548, top - 129, f"{int(e.evaluated_rows)} evaluated of", 6.8, color=MUTED)
        txt(o, 548, top - 140, f"{int(e.appearances_total)} appearances", 6.8, color=MUTED)
        facts[lab] = {k: (v.item() if hasattr(v, "item") else v) for k, v in e.items()}
    txt(o, 146, 164, "appearance (all seasons in data)", 6.8, ha="center", color=MUTED)
    txt(o, 415, 164, "evaluated test appearance", 6.8, ha="center", color=MUTED)
    # population
    txt(o, 2, 132, f"D   All {int(pop.eligible)} eligible outfield players: rating error minus last-five error", 8.6, fontweight="bold")
    ax = axes_at(fig, 30, 36, 600, 82)
    v = al["diff"].to_numpy()
    bins = np.arange(np.floor(v.min() / .15), np.ceil(v.max() / .15) + 1) * .15
    ax.hist(v[v < 0], bins=bins, color=tint(RATING, .35))
    ax.hist(v[v >= 0], bins=bins, color=tint(PLAIN, .35))
    ax.axvline(0, color=INK, lw=.8, ls=(0, (3, 2)))
    top_ = ax.get_ylim()[1]
    for lab in "ABC":
        val = m.loc[lab].diff_A_minus_last5
        ax.annotate(lab, (val, top_ * .55), (val, top_ * .93), ha="center", fontsize=8, fontweight="bold",
                    arrowprops=dict(arrowstyle="-|>", lw=.8, color=INK))
    ax.tick_params(labelsize=6.8, pad=1)
    ax.set_ylabel("players", fontsize=6.8, labelpad=1)
    ax.text(.01, .8, f"rating closer: {100 * pop.share_A_beats_last5:.0f}% of players", transform=ax.transAxes, fontsize=7.2)
    ax.text(.99, .8, "last five closer", transform=ax.transAxes, fontsize=7.2, ha="right")
    txt(o, 330, 9, f"MAE difference (points). Against the EWMA the rating was closer for {100 * pop.share_A_beats_ewma:.0f}% of the same "
        f"players, against career average for {100 * pop.share_A_beats_career:.0f}%.", 6.8, ha="center", color=MUTED)
    FACTS["fig12"] = dict(players=facts, population=pop.to_dict())
    save(fig, "fig12")


main()
