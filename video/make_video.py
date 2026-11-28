#!/usr/bin/env python3
"""Render a ~1 minute video walkthrough of this project's key findings.

Every number on screen is computed from walmart_clean_data.csv when the script
runs, so the video stays in sync with the analysis.

Usage:   python video/make_video.py
Needs:   pandas, matplotlib, numpy, and ffmpeg (with libx264) on PATH.
Output:  video/walmart_sales_findings.mp4  (1920x1080, 30 fps, H.264)
         video/thumbnail.png
"""
import shutil
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import logging

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "video"
OUT_MP4 = OUT_DIR / "walmart_sales_findings.mp4"
OUT_THUMB = OUT_DIR / "thumbnail.png"

W, H, FPS = 1920, 1080, 30
XFADE = 0.6  # seconds of overlap between scenes

# Palette (dark theme)
BG = "#0E1726"
PANEL = "#162236"
FG = "#F1F5F9"
MUTED = "#94A3B8"
FAINT = "#475569"
SLATE = "#64748B"
ACCENT = "#38BDF8"   # sky
ACCENT2 = "#F59E0B"  # amber
VIOLET = "#A78BFA"
GOOD = "#34D399"
BAD = "#F87171"

plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"],
    "font.size": 24,
    "text.color": FG,
    "axes.edgecolor": FAINT,
})


# --------------------------------------------------------------------------
# Data: every figure shown in the video is computed here
# --------------------------------------------------------------------------
def load_stats():
    df = pd.read_csv(ROOT / "walmart_clean_data.csv")
    df["year"] = pd.to_datetime(df["date"], format="%d/%m/%y").dt.year
    df["profit"] = df["total"] * df["profit_margin"]

    s = {
        "rows": len(df),
        "branches": df["branch"].nunique(),
        "cities": df["city"].nunique(),
        "first_year": int(df["year"].min()),
        "last_year": int(df["year"].max()),
    }

    # Data check: transactions per category per year
    cov = df.pivot_table(index="category", columns="year", values="invoice_id",
                         aggfunc="count", fill_value=0)
    cov = cov.loc[cov.sum(axis=1).sort_values(ascending=False).index]
    # categories present in every year first, 2019-only last
    cov = cov.loc[sorted(cov.index, key=lambda c: (-(cov.loc[c] > 0).sum(), -cov.loc[c].sum()))]
    s["coverage"] = cov
    s["only_first_year"] = [c for c in cov.index if (cov.loc[c] > 0).sum() == 1]

    # Revenue by year
    s["rev_year"] = df.groupby("year")["total"].sum()

    # Price vs volume bridge 2022 -> 2023, by category (same method as the notebook)
    yy = df[df["year"].isin([2022, 2023])]
    c = yy.groupby(["category", "year"]).agg(rev=("total", "sum"), units=("quantity", "sum")).unstack()
    p22 = c["rev"][2022] / c["units"][2022]
    p23 = c["rev"][2023] / c["units"][2023]
    s["rev22"] = c["rev"][2022].sum()
    s["rev23"] = c["rev"][2023].sum()
    s["vol_eff"] = ((c["units"][2023] - c["units"][2022]) * p22).sum()
    s["price_eff"] = ((p23 - p22) * c["units"][2023]).sum()
    assert abs(s["vol_eff"] + s["price_eff"] - (s["rev23"] - s["rev22"])) < 0.01
    s["inv22"] = int((yy["year"] == 2022).sum())
    s["inv23"] = int((yy["year"] == 2023).sum())

    # Branch change 2022 -> 2023
    b = yy.groupby(["branch", "year"])["total"].sum().unstack()
    b["chg"] = (b[2023] / b[2022] - 1) * 100
    b = b.sort_values("chg")
    s["branch_chg"] = b["chg"]
    s["n_declined"] = int((b["chg"] < 0).sum())
    s["n_grew"] = int((b["chg"] > 0).sum())

    # Profit by category
    s["profit_cat"] = df.groupby("category")["profit"].sum().sort_values(ascending=False)

    # Payments
    s["pay_share"] = df["payment_method"].value_counts(normalize=True)
    top = (df.groupby(["branch", "payment_method"]).size().reset_index(name="n")
             .sort_values(["branch", "n"], ascending=[True, False]).drop_duplicates("branch"))
    s["pay_top_branch"] = top["payment_method"].value_counts()

    # Shifts (same definition as Q7 in MY SQL.sql)
    hour = pd.to_datetime(df["time"], format="%H:%M:%S").dt.hour
    shift = np.where(hour < 12, "Morning", np.where(hour <= 17, "Afternoon", "Evening"))
    s["shift_share"] = pd.Series(shift).value_counts(normalize=True)
    return s


# --------------------------------------------------------------------------
# Animation helpers
# --------------------------------------------------------------------------
def clamp(x):
    return max(0.0, min(1.0, x))


def ease(x):
    """Ease-out cubic on [0, 1]."""
    x = clamp(x)
    return 1 - (1 - x) ** 3


def prog(t, start, dur=0.6):
    return ease((t - start) / dur)


def txt(fig, x, y, s, t, start, size=26, color=FG, weight="normal", ha="left",
        va="baseline", dur=0.6, rise=0.018, **kw):
    """Text that fades in and rises slightly into place."""
    a = prog(t, start, dur)
    if a <= 0:
        return
    fig.text(x, y - rise * (1 - a), s, fontsize=size, color=color, weight=weight,
             ha=ha, va=va, alpha=a, **kw)


def mix(c1, c2, f):
    a = np.array(matplotlib.colors.to_rgb(c1))
    b = np.array(matplotlib.colors.to_rgb(c2))
    return tuple(a + (b - a) * clamp(f))


def k(v):
    return f"${v / 1000:,.1f}K"


def chrome(fig, t, idx, total, kicker, headline, sub=None):
    """Shared scene furniture: kicker, headline, sub-heading, counter, footer."""
    txt(fig, 0.07, 0.885, kicker, t, 0.05, size=20, color=ACCENT, weight="semibold")
    txt(fig, 0.07, 0.80, headline, t, 0.15, size=54, weight="bold")
    if sub:
        txt(fig, 0.07, 0.745, sub, t, 0.35, size=24, color=MUTED)
    fig.text(0.93, 0.885, f"{idx:02d} / {total:02d}", fontsize=20, color=FAINT, ha="right")
    fig.text(0.07, 0.04, "Data: Walmart 10K sales dataset (Kaggle)  ·  Analysis in Python + MySQL",
             fontsize=16, color=FAINT)


def plain_axes(fig, rect, xlim, ylim):
    ax = fig.add_axes(rect)
    ax.set_facecolor(BG)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return ax


def rounded(ax, x, y, w, h, color, alpha=1.0, pad=0.0, r=0.02, fill=True, lw=0, ec=None, **kw):
    box = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={pad},rounding_size={r}",
                         fc=color if fill else "none", ec=ec or color, lw=lw, alpha=alpha,
                         clip_on=False, **kw)
    ax.add_patch(box)
    return box


# --------------------------------------------------------------------------
# Scenes. Each takes (fig, t, stats, idx, total), t in seconds from scene start
# --------------------------------------------------------------------------
def s_title(fig, t, S, idx, total):
    fig.add_artist(Rectangle((0.07, 0.655), 0.14 * prog(t, 0.2, 0.9), 0.007,
                             transform=fig.transFigure, color=ACCENT))
    txt(fig, 0.07, 0.70, "PORTFOLIO PROJECT  ·  PYTHON + SQL", t, 0.1, size=22,
        color=ACCENT, weight="semibold")
    txt(fig, 0.07, 0.53, "Walmart Sales Analysis", t, 0.3, size=100, weight="bold")
    txt(fig, 0.07, 0.455, "What the transactions say about growth, branches and customers",
        t, 0.6, size=32, color=MUTED)

    years = S["last_year"] - S["first_year"] + 1
    tiles = [(S["rows"], "transactions"), (S["branches"], "branches"),
             (S["cities"], "US cities"),
             (years, f"years, {S['first_year']} to {S['last_year']}")]
    for i, (n, label) in enumerate(tiles):
        x, st = 0.07 + i * 0.215, 1.1 + i * 0.18
        a = prog(t, st, 0.6)
        if a <= 0:
            continue
        val = int(round(n * ease((t - st) / 1.3)))
        fig.add_artist(Rectangle((x, 0.215), 0.004, 0.13, transform=fig.transFigure,
                                 color=ACCENT, alpha=a))
        fig.text(x + 0.016, 0.28, f"{val:,}", fontsize=64, weight="bold", alpha=a)
        fig.text(x + 0.016, 0.235, label, fontsize=22, color=MUTED, alpha=a)


def s_datacheck(fig, t, S, idx, total):
    chrome(fig, t, idx, total, "STEP 1  ·  DATA CHECK", "Check coverage before comparing years",
           "Transactions per category per year")
    cov = S["coverage"]
    cats, years = list(cov.index), list(cov.columns)
    nr, nc = len(cats), len(years)
    ax = plain_axes(fig, [0.24, 0.13, 0.42, 0.54], (0, nc), (-0.9, nr))
    vmax = np.log1p(cov.values.max())

    for j, yr in enumerate(years):
        st = 0.8 + 0.3 * j
        a = prog(t, st, 0.5)
        if a <= 0:
            continue
        ax.text(j + 0.5, -0.45, str(yr), ha="center", va="center", fontsize=22,
                color=MUTED, alpha=a)
        for i, cat in enumerate(cats):
            n = cov.loc[cat, yr]
            y = nr - 1 - i
            f = np.log1p(n) / vmax if n else 0
            col = mix(PANEL, ACCENT, 0.25 + 0.75 * f) if n else PANEL
            rounded(ax, j + 0.06, y + 0.08, 0.88, 0.84, col, alpha=a, r=0.08)
            ax.text(j + 0.5, y + 0.5, f"{n:,}", ha="center", va="center", fontsize=22,
                    color=(BG if f > 0.75 else FG) if n else FAINT, alpha=a,
                    weight="semibold" if n else "normal")

    for i, cat in enumerate(cats):
        a = prog(t, 0.5 + 0.08 * i, 0.5)
        ax.text(-0.15, nr - 1 - i + 0.5, cat, ha="right", va="center", fontsize=23,
                color=FG, alpha=a)

    only = S["only_first_year"]
    n_only = len(only)
    # Highlight the categories that exist only in the first year
    a = prog(t, 3.0, 0.6)
    if a > 0:
        rounded(ax, -2.6, 0.0, nc + 2.6, n_only, ACCENT2, alpha=a, r=0.12, fill=False, lw=3)
    # Highlight the like-for-like window
    a2 = prog(t, 5.0, 0.6)
    if a2 > 0:
        rounded(ax, nc - 2 + 0.0, n_only, 2.0, nr - n_only, GOOD, alpha=a2, r=0.12,
                fill=False, lw=3)

    txt(fig, 0.71, 0.58, f"{n_only} of {nr}", t, 3.3, size=64, color=ACCENT2, weight="bold")
    txt(fig, 0.71, 0.53, f"categories appear only in {S['first_year']},", t, 3.5,
        size=26)
    txt(fig, 0.71, 0.495, f"which inflates {S['first_year']} revenue", t, 3.6, size=26)
    txt(fig, 0.71, 0.37, "So year-on-year comparisons", t, 5.2, size=26, color=GOOD)
    txt(fig, 0.71, 0.335, "use 2022 vs 2023, when the", t, 5.3, size=26, color=GOOD)
    txt(fig, 0.71, 0.30, "category list is the same", t, 5.4, size=26, color=GOOD)


def s_revenue(fig, t, S, idx, total):
    rev = S["rev_year"]
    growth = (rev[2023] / rev[2022] - 1) * 100
    chrome(fig, t, idx, total, "REVENUE", f"Like for like, revenue grew {growth:.1f}% in 2023",
           "Total revenue by year")
    years = list(rev.index)
    ymax = rev.max() * 1.25
    ax = plain_axes(fig, [0.10, 0.17, 0.80, 0.52], (-0.6, len(years) - 0.4), (0, ymax))
    for i, yr in enumerate(years):
        st = 0.6 + 0.18 * i
        g = prog(t, st, 1.0)
        if g <= 0:
            continue
        col = ACCENT if yr in (2022, 2023) else (FAINT if yr == years[0] else SLATE)
        ax.add_patch(Rectangle((i - 0.3, 0), 0.6, rev[yr] * g, color=col, clip_on=False))
        ax.text(i, -ymax * 0.05, str(yr), ha="center", va="top", fontsize=24, color=MUTED)
        la = prog(t, st + 0.8, 0.4)
        ax.text(i, rev[yr] * g + ymax * 0.02, k(rev[yr]), ha="center", va="bottom",
                fontsize=24, weight="semibold", alpha=la)

    a = prog(t, 2.8, 0.6)
    if a > 0:
        i0, i1 = years.index(2022), years.index(2023)
        top = max(rev[2022], rev[2023]) + ymax * 0.17
        ax.plot([i0, i0, i1, i1], [rev[2022] + ymax * 0.12, top, top, rev[2023] + ymax * 0.12],
                color=GOOD, lw=3, alpha=a, solid_capstyle="round")
        ax.text((i0 + i1) / 2, top + ymax * 0.02, f"+{growth:.1f}%", ha="center", va="bottom",
                fontsize=34, weight="bold", color=GOOD, alpha=a)
    a = prog(t, 3.6, 0.6)
    if a > 0:
        ncat = S["coverage"].gt(0).sum()
        for i, yr in enumerate(years):
            first = i == 0
            ax.text(i, ymax * 0.04, f"{ncat[yr]} categories", ha="center", va="bottom",
                    fontsize=18, weight="semibold", alpha=a,
                    color=ACCENT2 if first else (BG if yr in (2022, 2023) else FG))


def s_bridge(fig, t, S, idx, total):
    chrome(fig, t, idx, total, "STEP 2  ·  PRICE VS VOLUME BRIDGE",
           "Price did more of the work than volume", "Revenue bridge, 2022 → 2023")
    r22, r23, ve, pe = S["rev22"], S["rev23"], S["vol_eff"], S["price_eff"]
    base = 200_000
    ax = plain_axes(fig, [0.08, 0.18, 0.54, 0.50], (-0.6, 3.6), (base, 240_000))
    bars = [
        ("2022 revenue", base, r22, SLATE, k(r22)),
        ("Volume effect", r22, r22 + ve, GOOD, "+" + k(ve)),
        ("Price effect", r22 + ve, r23, ACCENT2, "+" + k(pe)),
        ("2023 revenue", base, r23, ACCENT, k(r23)),
    ]
    for i, (label, lo, hi, col, vlab) in enumerate(bars):
        st = 0.7 + 0.8 * i
        g = prog(t, st, 0.7)
        if g <= 0:
            continue
        ax.add_patch(Rectangle((i - 0.32, lo), 0.64, (hi - lo) * g, color=col, clip_on=False))
        ax.text(i, base - 1500, label, ha="center", va="top", fontsize=22, color=MUTED)
        la = prog(t, st + 0.5, 0.4)
        ax.text(i, hi + 800, vlab, ha="center", va="bottom", fontsize=26, weight="bold",
                color=col if i in (1, 2) else FG, alpha=la)
        if i < 3 and prog(t, st + 0.7, 0.3) > 0:
            ax.plot([i + 0.32, i + 0.68], [hi, hi], color=FAINT, lw=2, ls=(0, (4, 4)),
                    alpha=prog(t, st + 0.7, 0.3))
    fig.text(0.08, 0.095, "Axis starts at $200K", fontsize=16, color=FAINT,
             alpha=prog(t, 1.0, 0.5))

    chg = r23 - r22
    x = 0.655
    txt(fig, x, 0.60, f"{pe / chg * 100:.0f}%", t, 4.2, size=70, weight="bold", color=ACCENT2)
    txt(fig, x, 0.555, "of growth came from higher prices", t, 4.35, size=24)
    txt(fig, x, 0.45, f"{ve / chg * 100:.0f}%", t, 5.0, size=70, weight="bold", color=GOOD)
    txt(fig, x, 0.405, "came from selling more units", t, 5.15, size=24)
    txt(fig, x, 0.30, f"Invoices: {S['inv22']:,} → {S['inv23']:,}", t, 6.0, size=30,
        weight="semibold")
    txt(fig, x, 0.26, "Visits were flat. Growth came from", t, 6.15, size=22, color=MUTED)
    txt(fig, x, 0.23, "bigger, pricier baskets.", t, 6.2, size=22, color=MUTED)


def s_branches(fig, t, S, idx, total):
    nd, ng, n = S["n_declined"], S["n_grew"], len(S["branch_chg"])
    chrome(fig, t, idx, total, "BRANCH PERFORMANCE",
           f"{nd} of {n} branches shrank while the total grew",
           "Revenue change by branch, 2022 → 2023")
    chg = S["branch_chg"].values  # sorted ascending: declines first
    ax = plain_axes(fig, [0.07, 0.15, 0.33, 0.52], (0, 10), (0, 10))
    ax.set_aspect("equal", adjustable="box", anchor="W")
    for kk, v in enumerate(chg):
        a = prog(t, 0.6 + kk * 0.018, 0.3)
        if a <= 0:
            continue
        r, c = divmod(kk, 10)
        col = BAD if v < 0 else (GOOD if v > 0 else SLATE)
        ax.add_patch(Circle((c + 0.5, 9.5 - r), 0.36 * a, color=col))
    la = prog(t, 2.6, 0.5)
    fig.text(0.07, 0.10, "●", fontsize=26, color=BAD, alpha=la)
    fig.text(0.088, 0.10, f"{nd} declined", fontsize=24, alpha=la)
    fig.text(0.20, 0.10, "●", fontsize=26, color=GOOD, alpha=la)
    fig.text(0.218, 0.10, f"{ng} grew", fontsize=24, alpha=la)
    n_flat = n - nd - ng
    if n_flat:
        fig.text(0.31, 0.10, "●", fontsize=26, color=SLATE, alpha=la)
        fig.text(0.328, 0.10, f"{n_flat} unchanged", fontsize=24, alpha=la)

    worst = S["branch_chg"].head(5)
    txt(fig, 0.52, 0.64, "Five steepest declines", t, 3.0, size=26, weight="semibold")
    ax2 = plain_axes(fig, [0.62, 0.20, 0.30, 0.40], (0, 70), (-0.5, 4.5))
    for i, (br, v) in enumerate(worst.items()):
        st = 3.3 + 0.2 * i
        g = prog(t, st, 0.7)
        if g <= 0:
            continue
        y = 4 - i
        ax2.text(-3, y, br, ha="right", va="center", fontsize=24, color=FG, alpha=g)
        ax2.add_patch(Rectangle((0, y - 0.3), -v * g, 0.6, color=BAD, clip_on=False))
        ax2.text(-v * g + 1.5, y, f"{v:.0f}%", ha="left", va="center", fontsize=24,
                 weight="bold", color=BAD, alpha=prog(t, st + 0.5, 0.3))
    txt(fig, 0.52, 0.14, "A healthy total can hide a large group of weak branches.", t, 5.0,
        size=22, color=MUTED)


def s_profit(fig, t, S, idx, total):
    p = S["profit_cat"]
    share = p.iloc[:2].sum() / p.sum() * 100
    chrome(fig, t, idx, total, "PROFIT", f"Two categories earn {share:.0f}% of profit",
           "Total profit by category, all years")
    ax = plain_axes(fig, [0.26, 0.15, 0.36, 0.52], (0, p.max() * 1.25), (-0.5, len(p) - 0.5))
    for i, (cat, v) in enumerate(p.items()):
        st = 0.7 + 0.12 * i
        g = prog(t, st, 0.8)
        if g <= 0:
            continue
        y = len(p) - 1 - i
        col = ACCENT if i < 2 else SLATE
        ax.text(-p.max() * 0.03, y, cat, ha="right", va="center", fontsize=23, alpha=g)
        ax.add_patch(Rectangle((0, y - 0.32), v * g, 0.64, color=col, clip_on=False))
        ax.text(v * g + p.max() * 0.02, y, k(v), ha="left", va="center", fontsize=22,
                weight="semibold", alpha=prog(t, st + 0.6, 0.3))

    st = 2.4
    a = prog(t, st, 0.5)
    if a > 0:
        val = share * ease((t - st) / 1.2)
        fig.text(0.67, 0.54, f"{val:.0f}%", fontsize=110, weight="bold", color=ACCENT, alpha=a)
        fig.text(0.67, 0.49, f"of {k(p.sum())} total profit", fontsize=26, alpha=a)
    a = prog(t, 4.2, 0.6)
    if a > 0:
        fig.add_artist(FancyBboxPatch((0.67, 0.18), 0.26, 0.22,
                                      boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, fc=PANEL, ec=ACCENT2,
                                      lw=2, alpha=a))
        lines = ["Read with the data check:", "these are also the only large",
                 "categories sold after 2019,", "so coverage is part of the story."]
        for j, ln in enumerate(lines):
            fig.text(0.685, 0.355 - j * 0.042, ln, fontsize=21,
                     color=ACCENT2 if j == 0 else FG, weight="semibold" if j == 0 else "normal",
                     alpha=a)


def s_payments(fig, t, S, idx, total):
    sh = S["pay_share"]
    digital = (sh.get("Credit card", 0) + sh.get("Ewallet", 0)) * 100
    chrome(fig, t, idx, total, "CUSTOMERS", f"{digital:.0f}% of transactions are digital",
           "Share of transactions by payment method")
    names = {"Credit card": "Credit card", "Ewallet": "E-wallet", "Cash": "Cash"}
    cols = {"Credit card": ACCENT, "Ewallet": VIOLET, "Cash": SLATE}
    order = ["Credit card", "Ewallet", "Cash"]
    ax = plain_axes(fig, [0.07, 0.50, 0.86, 0.13], (0, 1), (0, 1))
    x0 = 0.0
    for i, m in enumerate(order):
        v = sh[m]
        st = 0.7 + 0.6 * i
        g = prog(t, st, 0.7)
        if g > 0:
            ax.add_patch(Rectangle((x0, 0), v * g - 0.004, 1, color=cols[m]))
            la = prog(t, st + 0.5, 0.3)
            ax.text(x0 + 0.015, 0.5, f"{names[m]}  {v * 100:.0f}%", va="center", fontsize=28,
                    weight="bold", color=BG, alpha=la)
        x0 += v

    txt(fig, 0.07, 0.40, "Most-used method in each branch", t, 2.8, size=26, weight="semibold")
    top = S["pay_top_branch"]
    nb = S["branches"]
    for i, m in enumerate(["Ewallet", "Credit card", "Cash"]):
        st = 3.1 + 0.25 * i
        a = prog(t, st, 0.5)
        if a <= 0:
            continue
        x = 0.07 + i * 0.29
        fig.add_artist(FancyBboxPatch((x, 0.12), 0.27, 0.22,
                                      boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, fc=PANEL, ec="none", alpha=a))
        n = int(top.get(m, 0))
        val = int(round(n * ease((t - st) / 1.0)))
        fig.text(x + 0.02, 0.215, f"{val}", fontsize=72, weight="bold", color=cols[m], alpha=a)
        fig.text(x + 0.02, 0.155, f"of {nb} branches: {names[m]}", fontsize=22, color=MUTED,
                 alpha=a)


def s_shifts(fig, t, S, idx, total):
    sh = S["shift_share"]
    peak = sh.idxmax()
    chrome(fig, t, idx, total, "CUSTOMERS", f"{peak}s are the peak",
           "Share of invoices by time of day")
    order = [("Morning", "before 12:00"), ("Afternoon", "12:00 to 17:59"),
             ("Evening", "18:00 and later")]
    ax = plain_axes(fig, [0.18, 0.25, 0.64, 0.43], (-0.6, 2.6), (0, 0.55))
    for i, (name, when) in enumerate(order):
        v = sh[name]
        st = 0.7 + 0.25 * i
        g = prog(t, st, 0.9)
        if g <= 0:
            continue
        col = ACCENT2 if name == peak else SLATE
        ax.add_patch(Rectangle((i - 0.3, 0), 0.6, v * g, color=col, clip_on=False))
        ax.text(i, -0.025, name, ha="center", va="top", fontsize=26, weight="semibold")
        ax.text(i, -0.075, when, ha="center", va="top", fontsize=20, color=MUTED)
        ax.text(i, v * g + 0.015, f"{v * 100:.0f}%", ha="center", va="bottom", fontsize=34,
                weight="bold", color=col if name == peak else FG,
                alpha=prog(t, st + 0.7, 0.3))
    txt(fig, 0.5, 0.095, "Shift staffing can follow the afternoon peak.", t, 3.0, size=24,
        color=MUTED, ha="center")


def s_outro(fig, t, S, idx, total):
    txt(fig, 0.07, 0.80, "HOW IT WAS BUILT", t, 0.05, size=20, color=ACCENT, weight="semibold")
    txt(fig, 0.07, 0.71, "Clean in Python. Answer in SQL.", t, 0.15, size=64, weight="bold")
    items = [
        ("pandas", "removed 51 duplicates and 31 incomplete rows, parsed prices"),
        ("MySQL 8", "CTEs, RANK() OVER (PARTITION BY ...), CASE aggregation"),
        ("matplotlib", "charts and the price vs volume bridge"),
    ]
    for i, (tool, what) in enumerate(items):
        st = 0.7 + 0.3 * i
        y = 0.56 - i * 0.085
        a = prog(t, st, 0.5)
        if a <= 0:
            continue
        fig.add_artist(Rectangle((0.07, y - 0.012), 0.004, 0.05, transform=fig.transFigure,
                                 color=ACCENT, alpha=a))
        fig.text(0.085, y, tool, fontsize=30, weight="bold", alpha=a)
        fig.text(0.215, y, what, fontsize=26, color=MUTED, alpha=a)

    txt(fig, 0.07, 0.24, "Code and queries", t, 2.0, size=22, color=MUTED)
    txt(fig, 0.07, 0.19, "github.com/bhbhavna/Walmart-Sales-Data-Analysis-with-SQL-Python",
        t, 2.1, size=30, weight="semibold")
    txt(fig, 0.07, 0.12, "bhbhavna.github.io", t, 2.4, size=30, weight="semibold", color=ACCENT)


# (scene function, duration in seconds, transition INTO the next scene)
SCENES = [
    (s_title, 5.5, "fade"),
    (s_datacheck, 8.5, "smoothleft"),
    (s_revenue, 7.0, "smoothleft"),
    (s_bridge, 9.5, "smoothleft"),
    (s_branches, 8.5, "smoothleft"),
    (s_profit, 8.0, "smoothleft"),
    (s_payments, 7.5, "smoothleft"),
    (s_shifts, 6.5, "fade"),
    (s_outro, 6.5, None),
]


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def render_scene(args):
    i, out_path, stats = args
    fn, dur, _ = SCENES[i]
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "fast",
           "-crf", "12", "-pix_fmt", "yuv420p", str(out_path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in range(int(round(dur * FPS))):
        fig.clf()
        fig.set_facecolor(BG)
        fn(fig, f / FPS, stats, i, len(SCENES) - 1)
        fig.canvas.draw()
        proc.stdin.write(fig.canvas.buffer_rgba())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed on scene {i}")
    plt.close(fig)
    return out_path


def assemble(parts, out):
    inputs = []
    for p in parts:
        inputs += ["-i", str(p)]
    chain, offset, prev = [], 0.0, "[0:v]"
    for i in range(1, len(parts)):
        offset += SCENES[i - 1][1] - XFADE
        label = f"[v{i}]"
        chain.append(f"{prev}[{i}:v]xfade=transition={SCENES[i - 1][2]}:"
                     f"duration={XFADE}:offset={offset:.3f}{label}")
        prev = label
    total = sum(d for _, d, _ in SCENES) - XFADE * (len(SCENES) - 1)
    chain.append(f"{prev}fade=t=in:st=0:d=0.4,fade=t=out:st={total - 0.8:.3f}:d=0.8,"
                 f"format=yuv420p[out]")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", ";".join(chain),
           "-map", "[out]", "-c:v", "libx264", "-preset", "slow", "-crf", "20",
           "-tune", "animation", "-r", str(FPS), "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)
    return total


def main():
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found on PATH. Install it first (e.g. brew/apt/choco install ffmpeg).")
    stats = load_stats()
    OUT_DIR.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [(i, Path(tmp) / f"scene_{i:02d}.mp4", stats) for i in range(len(SCENES))]
        with Pool() as pool:
            parts = []
            for p in pool.imap(render_scene, jobs):
                print(f"rendered {p.name}")
                parts.append(p)
        total = assemble(parts, OUT_MP4)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "4.5", "-i", str(OUT_MP4),
                    "-frames:v", "1", "-vf", "scale=1280:-2", str(OUT_THUMB)], check=True)
    print(f"wrote {OUT_MP4.relative_to(ROOT)} ({total:.1f}s) and {OUT_THUMB.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
