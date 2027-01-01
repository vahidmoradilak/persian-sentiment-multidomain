"""Publication figures for the article (Persian labels, reshaped for matplotlib).

    python make_figures.py

Outputs PNGs in results/figures/ at 300 dpi.

NOTE: this variant writes Latin digits on the axes.  The figures embedded in the
submitted article are produced by ``make_figures_fa.py`` (Persian digits,
same layout); run that one to regenerate the submission artefacts.
"""

from __future__ import annotations

from pathlib import Path

import arabic_reshaper
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from bidi.algorithm import get_display
from matplotlib import font_manager
from sklearn.metrics import confusion_matrix

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)

DOMAIN_FA = {"snappfood": "اسنپ‌فود", "digikala": "دیجی‌کالا",
             "deepsentipers": "دیپ‌سنتی‌پرس"}
CLASS_FA = {0: "منفی", 1: "خنثی", 2: "مثبت"}
CFG_FA = {
    "no-hazm-normaliser": "بدون نرمال‌ساز hazm",
    "no-arabic-chars": "بدون یکسان‌سازی حروف عربی",
    "no-diacritics": "بدون حذف اعراب",
    "no-digits": "بدون تبدیل ارقام",
    "with-stopwords": "با حذف کلمات توقف",
    "keep-emoji": "نگه‌داشتن ایموجی",
    "no-repeat-collapse": "بدون یکسان‌سازی تکرار",
    "no-url-tagging": "بدون نشانک نشانی و منشن",
}
COLORS = {"snappfood": "#1f77b4", "digikala": "#d62728",
          "deepsentipers": "#2ca02c"}


def pick_font() -> str:
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Tahoma", "Vazirmatn", "B Nazanin", "Arial", "DejaVu Sans"):
        if name in available:
            return name
    return "DejaVu Sans"


FONT = pick_font()
plt.rcParams.update({"font.family": FONT, "axes.unicode_minus": False,
                     "figure.dpi": 300, "savefig.bbox": "tight"})


def fa(text: str) -> str:
    return get_display(arabic_reshaper.reshape(text))


def save(fig, name: str) -> None:
    path = FIG / name
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("saved", path)


# ----------------------------------------------------------------- figure 1
def fig_fewshot() -> None:
    l = pd.read_csv(RESULTS / "lodo_summary.csv")
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    shots = [0, 5, 25, 100, 500]
    for dom in ("deepsentipers", "digikala", "snappfood"):
        sub = l[(l.target == dom) & (l.model == "SVC-char+word")].set_index("shot")
        sub = sub.loc[[s for s in shots if s in sub.index]]
        x = np.arange(len(sub))
        ax.plot(x, sub.macro_f1, marker="o", ms=4, lw=1.6,
                color=COLORS[dom], label=fa(DOMAIN_FA[dom]))
        ax.fill_between(x, sub.macro_f1 - sub.f1_std, sub.macro_f1 + sub.f1_std,
                        color=COLORS[dom], alpha=0.14)
    ax.set_xticks(np.arange(len(shots)), [str(s) for s in shots])
    ax.set_xlabel(fa("تعداد نمونهٔ برچسب‌دار از هر کلاس (k)"))
    ax.set_ylabel(fa("F1 کلان"))
    ax.set_ylim(0.30, 0.65)
    ax.grid(alpha=0.25, ls=":")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(fa("منحنی کم‌نمونه در انتقال بین‌دامنه‌ای"), fontsize=10)
    save(fig, "fig1_fewshot_curve.png")


# ----------------------------------------------------------------- figure 2
def fig_per_class() -> None:
    b = pd.read_csv(RESULTS / "baselines_summary.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    width = 0.26
    for i, dom in enumerate(("snappfood", "digikala", "deepsentipers")):
        best = b[b.domain == dom].sort_values("macro_f1").iloc[-1]
        vals = [best.get("f1_0", np.nan), best.get("f1_1", np.nan),
                best.get("f1_2", np.nan)]
        xs = np.arange(3) + (i - 1) * width
        ax.bar(xs, vals, width, color=COLORS[dom],
               label=fa(DOMAIN_FA[dom]) + f" ({best['model']})")
        for x, v in zip(xs, vals):
            if not np.isnan(v):
                ax.text(x, v + 0.012, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(np.arange(3), [fa(CLASS_FA[c]) for c in (0, 1, 2)])
    ax.set_ylabel(fa("F1 هر کلاس"))
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.16))
    ax.set_title(fa("عملکرد بهترین مدل درون‌دامنه‌ای به تفکیک کلاس"), fontsize=10)
    save(fig, "fig2_per_class_f1.png")


# ----------------------------------------------------------------- figure 3
def fig_ablation() -> None:
    p = RESULTS / "ablation_summary.csv"
    if not p.exists():
        print("ablation summary missing — skip fig3")
        return
    a = pd.read_csv(p)
    base = (a[a.config == "full (default)"]
            .set_index(["domain", "features"]).macro_f1)
    a["delta"] = a.apply(
        lambda r: r.macro_f1 - base.get((r.domain, r.features), np.nan), axis=1)
    cfgs = [c for c in a.config.unique() if c != "full (default)"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    height = 0.26
    for i, dom in enumerate(("deepsentipers", "digikala", "snappfood")):
        sub = a[(a.domain == dom)].groupby("config").delta.mean()
        sub = sub.reindex(cfgs)
        ax.barh(np.arange(len(cfgs)) + (i - 1) * height, sub.values, height,
                color=COLORS[dom], label=fa(DOMAIN_FA[dom]))
    ax.set_yticks(np.arange(len(cfgs)),
                  [fa(CFG_FA.get(c, c.replace("no-", "بدون ").replace("-", " ")))
                   for c in cfgs], fontsize=7.5)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(fa("تغییر F1 کلان نسبت به پیش‌پردازش پیش‌فرض"))
    ax.grid(axis="x", alpha=0.25, ls=":")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(fa("مطالعهٔ حذف مؤلفه‌های پیش‌پردازش"), fontsize=10)
    save(fig, "fig3_preprocessing_ablation.png")


# ----------------------------------------------------------------- figure 4
def fig_confusion() -> None:
    preds = pd.read_csv(RESULTS / "baselines_predictions.csv.gz")
    b = pd.read_csv(RESULTS / "baselines_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.9))
    for ax, dom in zip(axes, ("snappfood", "digikala", "deepsentipers")):
        model = b[b.domain == dom].sort_values("macro_f1").iloc[-1]["model"]
        sub = preds[(preds.domain == dom) & (preds.model == model)]
        cm = confusion_matrix(sub.y, sub.pred, labels=[0, 1, 2], normalize="true")
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                        fontsize=7, color="white" if cm[i, j] > 0.55 else "black")
        ax.set_xticks(range(3), [fa(CLASS_FA[c]) for c in (0, 1, 2)], fontsize=8)
        ax.set_yticks(range(3), [fa(CLASS_FA[c]) for c in (0, 1, 2)], fontsize=8)
        ax.set_title(fa(DOMAIN_FA[dom]) + f"\n{model}", fontsize=8.5)
        ax.set_xlabel(fa("پیش‌بینی"), fontsize=8)
        ax.set_ylabel(fa("برچسب واقعی"), fontsize=8)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    save(fig, "fig4_confusion_matrices.png")


# ----------------------------------------------------------------- figure 5
def fig_bootstrap() -> None:
    p = RESULTS / "bootstrap_ci.csv"
    if not p.exists():
        print("bootstrap missing — skip fig5")
        return
    bs = pd.read_csv(p)
    agg = (bs.groupby(["target", "model", "shot"])
             .agg(delta=("delta", "mean"), lo=("ci_low", "min"),
                  hi=("ci_high", "max")).reset_index())
    agg = agg[agg.model == "SVC-char+word"]
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    shots = [5, 25, 100, 500]
    for j, dom in enumerate(("deepsentipers", "digikala", "snappfood")):
        sub = agg[agg.target == dom].set_index("shot")
        for i, shot in enumerate(shots):
            if shot not in sub.index:
                continue
            r = sub.loc[shot]
            y = i + (j - 1) * 0.22
            ax.errorbar(r.delta, y, xerr=[[r.delta - r.lo], [r.hi - r.delta]],
                        fmt="o", ms=4, color=COLORS[dom], capsize=3, lw=1.2)
    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.set_yticks(np.arange(len(shots)), [f"k={s}" for s in shots])
    ax.set_xlabel(fa("تفاضل F1 کلان نسبت به حالت بدون نمونه (بازهٔ ۹۵٪)"))
    ax.grid(axis="x", alpha=0.25, ls=":")
    handles = [plt.Line2D([], [], marker="o", ls="", color=COLORS[d],
                          label=fa(DOMAIN_FA[d])) for d in
               ("deepsentipers", "digikala", "snappfood")]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    ax.set_title(fa("بوت‌استرپ جفتی سود کم‌نمونه"), fontsize=10)
    save(fig, "fig5_bootstrap_delta.png")


if __name__ == "__main__":
    fig_fewshot()
    fig_per_class()
    fig_ablation()
    fig_confusion()
    fig_bootstrap()
