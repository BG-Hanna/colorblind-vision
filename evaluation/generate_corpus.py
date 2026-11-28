"""Generate the evaluation corpus and data/corpus/ground_truth.json.

Run from the project root:   python evaluation/generate_corpus.py

Data: Gapminder (plotly.express.data.gapminder), saved as data/gapminder.csv.
Every chart is rendered twice (matplotlib and seaborn), at 2 dpi, then the
supported PNGs are re-saved as JPG at 3 qualities. The supported dpi-100 charts also
get a transparent-background PNG twin (RGBA). Everything is deterministic
(no randomness), so re-running gives the same corpus.
"""
import datetime
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly
import plotly.express as px
import seaborn as sns
from matplotlib.colors import to_hex
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CORPUS = DATA / "corpus"
PNG_DIR, JPG_DIR = CORPUS / "png", CORPUS / "jpg"

FIGSIZE = (8, 6)               # inches -> 800x600 at dpi 100, 1600x1200 at dpi 200
DPIS = (100, 200)
JPEG_QUALITIES = (95, 75, 50)
LINE_WIDTH_PT = 2.5            # >= 2 px at every dpi (see risk table)
MARKER_S = 45
BACKGROUND = "#FFFFFF"
SOURCE_URL = "https://www.gapminder.org"

CONTINENTS = ["Africa", "Americas", "Asia", "Europe", "Oceania"]
DECADES = [1952, 1962, 1972, 1982, 1992, 2002]


# ----------------------------------------------------------------- palettes
def sample_cmap(name, n):
    cmap = matplotlib.colormaps[name]
    return [to_hex(cmap(v)).upper() for v in np.linspace(0.05, 0.95, n)]


# name -> (5 hex colours, expected_quality used for the score-validity test)
PALETTES = {
    "red_green":   (["#D62728", "#2CA02C", "#E8743B", "#8BC34A", "#8E1B1B"], "bad"),
    "rainbow_jet": (sample_cmap("jet", 5), "mixed"),
    "pastel":      (["#FBB4AE", "#B3CDE3", "#CCEBC5", "#DECBE4", "#FED9A6"], "bad"),
    "tab10":       ([to_hex(c).upper() for c in plt.get_cmap("tab10").colors[:5]], "mixed"),
    "okabe_ito":   (["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2"], "good"),
    "viridis":     (sample_cmap("viridis", 5), "good"),
}
SINGLE_COLOUR = "#2A6FBB"
HEATMAP_CMAPS = {"jet": "jet", "viridis": "viridis", "red_green": "RdYlGn"}


# --------------------------------------------------------------------- data
def load_data():
    df = px.data.gapminder()
    DATA.mkdir(exist_ok=True)
    df.to_csv(DATA / "gapminder.csv", index=False)
    d07 = df[df.year == 2007]
    top = d07.sort_values("pop", ascending=False).country.tolist()   # by 2007 population
    return df, d07, top


# ----------------------------------------------------------- figure helpers
def new_fig(legend_right=False):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    if legend_right:
        fig.subplots_adjust(left=0.11, right=0.78, bottom=0.12, top=0.90)
    return fig, ax


def finish(fig, legend_right=False):
    if not legend_right:
        fig.tight_layout()


def legend_right_mpl(ax, handles=None, **kw):
    ax.legend(handles=handles, title="Continent", loc="upper left",
              bbox_to_anchor=(1.02, 1.0), frameon=False, **kw)


def legend_right_sns(ax, title="Continent"):
    sns.move_legend(ax, "upper left", bbox_to_anchor=(1.02, 1.0), title=title, frameon=False)


# ------------------------------------------------- supported chart builders
# Each returns a matplotlib Figure. `cols` is {continent: hex}.
def scatter(lib, df, d07, cols):
    fig, ax = new_fig(legend_right=True)
    if lib == "mpl":
        for c in CONTINENTS:
            d = d07[d07.continent == c]
            ax.scatter(d.gdpPercap, d.lifeExp, s=MARKER_S, color=cols[c], label=c, linewidths=0)
        legend_right_mpl(ax, markerscale=1.5)
    else:
        sns.scatterplot(data=d07, x="gdpPercap", y="lifeExp", hue="continent", hue_order=CONTINENTS,
                        palette=cols, s=MARKER_S, linewidth=0, ax=ax)
        legend_right_sns(ax)
    ax.set_xscale("log")
    ax.set_xlabel("GDP per capita (log scale)")
    ax.set_ylabel("Life expectancy (years)")
    ax.set_title("Life expectancy vs GDP per capita, 2007")
    return fig


def line(lib, df, d07, cols):
    agg = df.groupby(["year", "continent"], as_index=False).lifeExp.mean()
    fig, ax = new_fig(legend_right=True)
    if lib == "mpl":
        for c in CONTINENTS:
            d = agg[agg.continent == c]
            ax.plot(d.year, d.lifeExp, color=cols[c], lw=LINE_WIDTH_PT, label=c)
        legend_right_mpl(ax)
    else:
        sns.lineplot(data=agg, x="year", y="lifeExp", hue="continent", hue_order=CONTINENTS,
                     palette=cols, linewidth=LINE_WIDTH_PT, errorbar=None, ax=ax)
        legend_right_sns(ax)
    ax.set_xlabel("Year")
    ax.set_ylabel("Mean life expectancy (years)")
    ax.set_title("Life expectancy over time")
    return fig


def bar(lib, df, d07, cols):
    m = d07.groupby("continent", as_index=False).lifeExp.mean()
    m = m.set_index("continent").loc[CONTINENTS].reset_index()
    fig, ax = new_fig()
    if lib == "mpl":
        ax.bar(m.continent, m.lifeExp, color=[cols[c] for c in m.continent], width=0.7)
    else:
        sns.barplot(data=m, x="continent", y="lifeExp", hue="continent", palette=cols,
                    order=CONTINENTS, saturation=1.0, errorbar=None, legend=False, ax=ax)
    ax.set_xlabel("Continent")
    ax.set_ylabel("Mean life expectancy (years)")
    ax.set_title("Mean life expectancy by continent, 2007")
    finish(fig)
    return fig


def stacked_bar(lib, df, d07, cols):
    agg = (df[df.year.isin(DECADES)].groupby(["year", "continent"], as_index=False)["pop"].sum())
    agg["pop_bn"] = agg["pop"] / 1e9
    fig, ax = new_fig(legend_right=True)
    if lib == "mpl":
        bottom = np.zeros(len(DECADES))
        for c in CONTINENTS:
            v = agg[agg.continent == c].set_index("year").loc[DECADES, "pop_bn"].values
            ax.bar([str(y) for y in DECADES], v, bottom=bottom, color=cols[c], label=c, width=0.8)
            bottom += v
        legend_right_mpl(ax)
    else:
        agg["year"] = agg["year"].astype(str)
        sns.histplot(data=agg, x="year", weights="pop_bn", hue="continent", hue_order=CONTINENTS,
                     multiple="stack", palette=cols, shrink=0.8, alpha=1, linewidth=0, ax=ax)
        legend_right_sns(ax)
    ax.set_xlabel("Year")
    ax.set_ylabel("Population (billions)")
    ax.set_title("Population by continent")
    return fig


def pie(lib, df, d07, cols):
    share = d07.groupby("continent")["pop"].sum().loc[CONTINENTS]
    fig, ax = new_fig()
    wedges, _ = ax.pie(share.values, colors=[cols[c] for c in CONTINENTS], startangle=90,
                       counterclock=False, wedgeprops=dict(edgecolor="white", linewidth=1.5))
    ax.legend(wedges, CONTINENTS, title="Continent", loc="center left",
              bbox_to_anchor=(1.0, 0.5), frameon=False)
    ax.set_title("Population share by continent, 2007")
    finish(fig)
    return fig


SUPPORTED = {"scatter": scatter, "line": line, "bar": bar, "stacked_bar": stacked_bar, "pie": pie}


# ----------------------------------------------- unsupported chart builders
def heatmap(lib, df, top, cmap):
    countries = top[:20]
    M = (df[df.country.isin(countries)].pivot(index="country", columns="year", values="lifeExp")
         .loc[countries])
    fig, ax = new_fig()
    if lib == "mpl":
        im = ax.imshow(M.values, cmap=cmap, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(len(M.columns)))
        ax.set_xticklabels(M.columns, rotation=45)
        ax.set_yticks(range(len(M.index)))
        ax.set_yticklabels(M.index, fontsize=8)
        fig.colorbar(im, ax=ax, label="Life expectancy")
    else:
        sns.heatmap(M, cmap=cmap, ax=ax, cbar_kws={"label": "Life expectancy"})
        ax.set_yticklabels(ax.get_yticklabels(), fontsize=8)
        ax.set_xlabel("")
        ax.set_ylabel("")
    ax.set_title("Life expectancy, 20 largest countries")
    finish(fig)
    return fig


def many_categories(lib, kind, df, d07, top, n):
    countries = top[:n]
    cols = dict(zip(countries, [c.upper() for c in sns.color_palette("husl", n).as_hex()]))
    fig, ax = new_fig(legend_right=(kind == "line"))
    if kind == "line":
        d = df[df.country.isin(countries)]
        if lib == "mpl":
            for c in countries:
                x = d[d.country == c]
                ax.plot(x.year, x.lifeExp, color=cols[c], lw=LINE_WIDTH_PT, label=c)
            legend_right_mpl(ax, fontsize=8)
            ax.get_legend().set_title("Country")
        else:
            sns.lineplot(data=d, x="year", y="lifeExp", hue="country", hue_order=countries,
                         palette=cols, linewidth=LINE_WIDTH_PT, errorbar=None, ax=ax)
            legend_right_sns(ax, title="Country")
            for t in ax.get_legend().get_texts():
                t.set_fontsize(8)
        ax.set_xlabel("Year")
        ax.set_ylabel("Life expectancy (years)")
    else:
        m = d07[d07.country.isin(countries)].set_index("country").loc[countries].reset_index()
        if lib == "mpl":
            ax.bar(m.country, m.lifeExp, color=[cols[c] for c in m.country], width=0.7)
        else:
            sns.barplot(data=m, x="country", y="lifeExp", hue="country", palette=cols, order=countries,
                        saturation=1.0, errorbar=None, legend=False, ax=ax)
        ax.tick_params(axis="x", rotation=45)
        ax.set_xlabel("")
        ax.set_ylabel("Life expectancy (years)")
    ax.set_title(f"{n} largest countries")
    finish(fig, legend_right=(kind == "line"))
    return fig, [cols[c] for c in countries], countries


def single_colour(lib, kind, df, d07):
    fig, ax = new_fig()
    if kind == "bar":
        m = d07.groupby("continent", as_index=False).lifeExp.mean()
        if lib == "mpl":
            ax.bar(m.continent, m.lifeExp, color=SINGLE_COLOUR, width=0.7)
        else:
            sns.barplot(data=m, x="continent", y="lifeExp", color=SINGLE_COLOUR, saturation=1.0,
                        errorbar=None, ax=ax)
        ax.set_ylabel("Mean life expectancy (years)")
    elif kind == "scatter":
        if lib == "mpl":
            ax.scatter(d07.gdpPercap, d07.lifeExp, s=MARKER_S, color=SINGLE_COLOUR, linewidths=0)
        else:
            sns.scatterplot(data=d07, x="gdpPercap", y="lifeExp", color=SINGLE_COLOUR, s=MARKER_S,
                            linewidth=0, ax=ax)
        ax.set_xscale("log")
        ax.set_xlabel("GDP per capita (log scale)")
        ax.set_ylabel("Life expectancy (years)")
    else:  # line
        w = df.groupby("year", as_index=False).lifeExp.mean()
        if lib == "mpl":
            ax.plot(w.year, w.lifeExp, color=SINGLE_COLOUR, lw=LINE_WIDTH_PT)
        else:
            sns.lineplot(data=w, x="year", y="lifeExp", color=SINGLE_COLOUR, linewidth=LINE_WIDTH_PT,
                         errorbar=None, ax=ax)
        ax.set_xlabel("Year")
        ax.set_ylabel("Mean life expectancy (years)")
    ax.set_title("Single-colour chart")
    finish(fig)
    return fig


# -------------------------------------------------------- ground truth bits
def measure(png_path, hexes):
    """Exact-colour pixel counts in the lossless PNG (flat interiors only)."""
    if not hexes:
        return None, None
    im = Image.open(png_path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)                      # transparent pixels become white
    arr = np.asarray(bg.convert("RGB"))
    counts = []
    for h in hexes:
        rgb = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.uint8)
        counts.append(int((arr == rgb).all(axis=2).sum()))
    total = sum(counts)
    return counts, [round(c / total, 5) if total else 0.0 for c in counts]


def make_record(base_id, lib, chart_type, palette_name, expected_quality, verdict, reason,
                categories, hexes, dpi, png_path, colourmap=None, transparent=False):
    w, h = FIGSIZE[0] * dpi, FIGSIZE[1] * dpi
    pixels, frac = measure(png_path, hexes)
    suffix = "_transparent" if transparent else ""
    rec = {
        "id": f"{base_id}_dpi{dpi}{suffix}",
        "file": f"corpus/png/{base_id}_dpi{dpi}{suffix}.png",
        # transparent images point to their opaque white twin
        "base_id": f"{base_id}_dpi{dpi}",
        "format": "png",
        "transparent": transparent,
        "jpeg_quality": None,
        "library": "matplotlib" if lib == "mpl" else "seaborn",
        "chart_type": chart_type,
        "palette_name": palette_name,
        "colourmap": colourmap,
        "expected_quality": expected_quality,
        "is_chart": True,
        "expected_verdict": verdict,
        "unsupported_reason": reason,
        "n_categories": len(hexes) if hexes else None,
        "categories": categories,
        "palette_hex": hexes,
        "pixel_counts": pixels,
        "area_frac": frac,
        "background_hex": BACKGROUND,
        "width_px": w,
        "height_px": h,
        "dpi": dpi,
        "line_width_px": round(LINE_WIDTH_PT * dpi / 72, 2) if chart_type == "line" else None,
    }
    return rec


def main():
    if CORPUS.exists():
        shutil.rmtree(CORPUS)
    PNG_DIR.mkdir(parents=True)
    JPG_DIR.mkdir(parents=True)
    (CORPUS / ".gitkeep").write_text("\n")

    df, d07, top = load_data()
    records = []

    def save(fig, base_id, transparent_twin=False):
        for dpi in DPIS:
            fig.savefig(PNG_DIR / f"{base_id}_dpi{dpi}.png", dpi=dpi, facecolor=BACKGROUND)
        if transparent_twin:
            fig.savefig(PNG_DIR / f"{base_id}_dpi100_transparent.png", dpi=100, transparent=True)
        plt.close(fig)

    # ---- supported: 5 chart types x 6 palettes x 2 libraries
    for lib in ("mpl", "sns"):
        ctx = sns.axes_style("whitegrid") if lib == "sns" else matplotlib.rc_context()
        with ctx:
            for chart_type, fn in SUPPORTED.items():
                for pname, (hexes, quality) in PALETTES.items():
                    cols = dict(zip(CONTINENTS, hexes))
                    base = f"{lib}_{chart_type}_{pname}"
                    save(fn(lib, df, d07, cols), base, transparent_twin=True)
                    for dpi in DPIS:
                        records.append(make_record(
                            base, lib, chart_type, pname, quality, "CHART_SUPPORTED", None,
                            CONTINENTS, hexes, dpi, PNG_DIR / f"{base}_dpi{dpi}.png"))
                    records.append(make_record(
                        base, lib, chart_type, pname, quality, "CHART_SUPPORTED", None,
                        CONTINENTS, hexes, 100, PNG_DIR / f"{base}_dpi100_transparent.png",
                        transparent=True))

        # ---- unsupported: continuous (heatmaps)
            for pname, cmap in HEATMAP_CMAPS.items():
                base = f"{lib}_heatmap_{pname}"
                save(heatmap(lib, df, top, cmap), base)
                for dpi in DPIS:
                    records.append(make_record(
                        base, lib, "heatmap", pname, None, "CHART_UNSUPPORTED", "continuous",
                        None, None, dpi, PNG_DIR / f"{base}_dpi{dpi}.png", colourmap=cmap))

        # ---- unsupported: too many categories (10 and 12 countries)
            for kind in ("line", "bar"):
                for n in (10, 12):
                    fig, hexes, countries = many_categories(lib, kind, df, d07, top, n)
                    base = f"{lib}_{kind}_n{n}_husl"
                    save(fig, base)
                    for dpi in DPIS:
                        records.append(make_record(
                            base, lib, kind, "husl", None, "CHART_UNSUPPORTED", "too_many_categories",
                            countries, hexes, dpi, PNG_DIR / f"{base}_dpi{dpi}.png"))

        # ---- unsupported: single colour
            for kind in ("bar", "scatter", "line"):
                base = f"{lib}_{kind}_single"
                save(single_colour(lib, kind, df, d07), base)
                for dpi in DPIS:
                    records.append(make_record(
                        base, lib, kind, "single", None, "CHART_UNSUPPORTED", "too_few_colours",
                        None, [SINGLE_COLOUR], dpi, PNG_DIR / f"{base}_dpi{dpi}.png"))

    # ---- JPG versions of the supported base set (dpi 100 PNGs)
    png_records = list(records)
    for rec in png_records:
        if rec["expected_verdict"] != "CHART_SUPPORTED" or rec["dpi"] != 100 or rec["transparent"]:
            continue
        src = ROOT / "data" / rec["file"]
        stem = rec["id"]
        for q in JPEG_QUALITIES:
            out = JPG_DIR / f"{stem}_q{q}.jpg"
            Image.open(src).convert("RGB").save(out, quality=q)
            jrec = dict(rec)
            jrec.update(id=f"{stem}_q{q}", file=f"corpus/jpg/{stem}_q{q}.jpg", base_id=rec["id"],
                        format="jpg", jpeg_quality=q)
            records.append(jrec)

    records.sort(key=lambda r: r["id"])

    meta = {
        "schema_version": 1,
        "dataset": "Gapminder (plotly.express.data.gapminder)",
        "source_url": SOURCE_URL,
        "generated_at": datetime.date.today().isoformat(),
        "deterministic": True,
        "figure_size_inches": list(FIGSIZE),
        "dpis": list(DPIS),
        "jpeg_qualities": list(JPEG_QUALITIES),
        "background_hex": BACKGROUND,   # colour of the image once alpha is composited onto white
        "libraries": ["matplotlib", "seaborn"],
        "library_versions": {
            "matplotlib": matplotlib.__version__, "seaborn": sns.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "plotly": plotly.__version__,
        },
        "n_images": len(records),
    }
    with open(CORPUS / "ground_truth.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "images": records}, f, indent=2, ensure_ascii=False)

    # ---- summary
    s = pd.DataFrame(records)
    print(f"{len(records)} images written to {CORPUS}")
    print(s.groupby(["expected_verdict", "format"]).size().to_string())
    low = [(r["id"], c, h) for r in records if r["pixel_counts"] and r["format"] == "png"
           for c, h in zip(r["pixel_counts"], r["palette_hex"]) if c < 30]
    if low:
        print(f"WARNING: {len(low)} colours with < 30 exact pixels (e.g. {low[0]})")


if __name__ == "__main__":
    main()