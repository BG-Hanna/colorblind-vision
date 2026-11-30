# Colour-Blind Checker (CVD Checker)

An image-based accessibility tool for categorical charts. **CVD Checker** evaluates whether the colours in a chart remain distinguishable for people with colour vision deficiencies and, when useful, recolours the chart with a colour-blind-friendly palette.


## Overview

CVD Checker accepts PNG or JPG chart images and runs them through a four-stage pipeline:

1. **Detect and validate** — determine whether the image is a chart and whether it falls within the supported chart scope.
2. **Extract category colours** — identify the chart's categorical colours, cluster similar colours, and filter background/blended pixels.
3. **Simulate and score** — simulate protanopia, deuteranopia, and tritanopia using the Machado et al. (2009) model, then calculate accessibility scores.
4. **Recolour when beneficial** — propose colours from the Okabe–Ito palette, recolour labelled category pixels, and score the resulting image again. Recolouring is kept only if it improves the average score by at least the configured minimum gain.

The tool provides both a **Streamlit web dashboard** and a **command-line interface (CLI)**.

## Features

- Chart validation with a reason when an image is rejected or unsupported.
- Categorical colour extraction and merging of near-identical colours.
- Full-severity simulations for three colour vision deficiency types:
  - **Protanopia** — red-cone deficiency
  - **Deuteranopia** — green-cone deficiency
  - **Tritanopia** — blue-cone deficiency
- Accessibility score from 0 to 100 for each simulated type, plus an average.
- Palette recommendations using the Okabe–Ito colour palette.
- Conditional recolouring with a safety check: recolouring is retained only when the average accessibility score improves by at least 10 points (`MIN_GAIN`).
- Before/after visual comparison, including the original chart and simulated views.
- Streamlit dashboard and CLI entry points.


## Supported input

| Supported | Details |
|---|---|
| Image formats | PNG and JPG/JPEG |
| Chart type | Categorical charts (e.g. bar, line, scatter, pie, stacked bar) |
| Category colours | 2–7 distinct flat colours |


Heatmaps, continuous colour scales, grayscale/no-category images, photographs, single-colour images, and charts outside the supported colour range may be rejected or reported as unsupported. **PNG is recommended**: JPEG compression can introduce colour artifacts and make category-colour extraction less reliable.

## Accessibility scoring

For each colour-vision simulation, the score is calculated from the worst pairwise CIEDE2000 colour difference:

\[
S = 100 \times \min\left(\frac{\Delta E_{\text{worst}}}{15}, 1\right)
\]

The score is capped at 100. Scores are interpreted as:

| Score | Interpretation |
|---:|---|
| 80–100 | Good |
| 50–79 | Marginal |
| Below 50 | Poor |

A chart is considered **already readable** when its average score is at least 80 and no individual simulation score is below 50. Otherwise, the tool considers recolouring, subject to the minimum improvement requirement.

## Project structure

```text
colorblind-vision/
├── app.py                       # Streamlit dashboard
├── pyproject.toml                # Package metadata and dependency configuration
├── requirements.txt                # Pinned dependencies
├── README.md
├── CHANGES.md                    # Project change notes
│
├── src/
│   └── cvdcheck/
│       ├── chart_detector.py       # Chart/image detection
│       ├── extract.py              # Category-colour extraction
│       ├── cvd.py                  # Colour-vision deficiency simulations
│       ├── score.py                # Accessibility scoring
│       ├── palette.py               # Palette proposal logic
│       ├── recolour.py              # Chart recolouring
│       ├── pipeline.py              # Main processing pipeline
│       ├── viz.py                   # Result panels and visualizations
│       ├── cli.py                   # CLI entry point
│       └── gate/                     # Detection, validation and image analysis
│           ├── config.py
│           ├── colour.py
│           ├── types.py
│           ├── validation.py
│           ├── clusters.py
│           ├── lightness.py
│           └── features.py
│
├── evaluation/
│   ├── generate_corpus.py           # Generate evaluation images
│   ├── make_test_data.py            # Prepare test data
│   ├── evaluate_gate.py             # Evaluate chart detection/gate
│   └── run_all.py                   # Run the evaluation suite
│
├── data/
│   ├── gapminder.csv
│   ├── corpus/                      # Evaluation charts and ground truth
│   ├── non_charts/                  # Negative examples for the chart gate
│   └── README.md                      # Dataset details
│
├── tests/                             # Automated unit and integration tests
├── results/                             # Evaluation summaries, tables and plots
├── report/                              # Project report materials
└── slides/                               # Presentation materials
```

### 1. Clone the repository
test 
```bash
git clone https://github.com/BG-Hanna/colorblind-vision.git
cd colorblind-vision
```

### 2. Create a virtual environment

**Linux (Debian/Ubuntu, Bash or Zsh):**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

```bat
py -m venv .venv
.venv\Scripts\activate.bat
```

### 3. Upgrade pip

```bash
python -m pip install --upgrade pip
```

### 4. Install dependencies

With the virtual environment activated:


```bash
python -m pip install -r requirements.txt
```

### 5. Install the project in editable mode

This registers the `cvdcheck` package from the `src/` directory in the active environment, so the CLI and imports can find it while you work on the source code.

```bash
python -m pip install -e .
```

## Usage

### Streamlit dashboard

Start the dashboard from the repository root:


```bash
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`). Open it in your browser, upload a PNG or JPG chart, and review the validation status, accessibility scores, simulations, and recolouring comparison.

### Command-line interface

Run the CLI with an image path:


```bash
python -m cvdcheck.cli path/to/chart.png
```

By default, generated outputs are saved under `results/cli/`. You can choose a different output directory:


```bash
python -m cvdcheck.cli path/to/chart.png --out results/my_run
```

Other CLI options:

```bash
python -m cvdcheck.cli --help
```

Use demonstration data (fake/demo output, not a real image analysis) to preview the reporting panel:

```bash
python -m cvdcheck.cli --demo normal
python -m cvdcheck.cli --demo good
python -m cvdcheck.cli --demo unsupported
python -m cvdcheck.cli --demo rejected
```

## Testing

Run the automated test suite from the repository root with the virtual environment activated:


```bash
python -m pytest
```

The current project report records **141 passing automated tests**.

## Evaluation

The evaluation scripts use a generated corpus with ground-truth labels. To run the full evaluation:


```bash
python evaluation/run_all.py
```

To regenerate the evaluation corpus:


```bash
python evaluation/generate_corpus.py
```

See [`data/README.md`](data/README.md) for dataset and corpus information. Evaluation output is written to the `results/` directory.

## Evaluation results

The latest project report describes an evaluation corpus of **414 images**: 360 supported charts, 40 unsupported charts, and 14 non-chart images. Reported results include:

| Metric | Result |
|---|---:|
| Chart-gate accuracy | 411 / 414 (**99.3%**) |
| Supported-chart gate detection | 100% on the 360 supported charts |
| Unsupported-chart detection | 100% on the 40 unsupported charts |
| Non-chart recall | 78.6% (2 flat images were accepted as charts) |
| Final verdict accuracy | 93.2% overall; PNG 100%, JPG approximately 86% |
| Palette ranking | 98.8% on 80 bad-vs-good palette pairs |
| Recoloured-chart mean score | 40.7 → 85.7 across 184 recoloured charts |
| Recoloured charts reaching “good” | 54.3% |
| Automated tests | 141 passing |
| Runtime | 0 crashes; approximately 0.9 seconds per image on one core in the report's evaluation |

These are results on the project's evaluation corpus, not a guarantee for every real-world chart.

## Limitations

- The tool is designed for categorical charts containing **2–7 flat category colours**; it is not a general-purpose chart understanding system.
- JPEG compression is a major limitation for colour extraction. Ghost colours and blurred edges can reduce extraction accuracy; PNG images are preferred.
- Flat-coloured non-chart images (such as some logos or illustrations) can be mistaken for charts, and some gradients may be classified as continuous scales.
- Very small categories may be missed due to the minimum pixel-share threshold.
- Recolouring may leave thin original-colour halos around edges where pixels are not confidently assigned to a category.
- The Okabe–Ito palette is less effective for tritanopia, and charts with seven categories cannot reach the current “good” average-score threshold using the available palette.
- Thresholds were tuned using the evaluation corpus, so evaluation performance may be optimistic for unseen images.

## Team

- **Merah Khaoula** — Chart detection / gate
- **Bouhouita Guermech Hanna** — Colour extraction and recolouring
- **Cheikh Bassa Fairouz** — Simulations, scoring, palette and pipeline
- **Djerrab Sarah** — Evaluation corpus, evaluation, visualization, CLI and dashboard


## References and methods

- Machado et al. (2009) colour-vision-deficiency simulation model.
- CIEDE2000 colour-difference metric for perceptual colour comparisons.
- Okabe–Ito colour palette for categorical visualization.


## License

No license file is currently included in the repository. If this project is intended for public reuse, add a license file and update this section before publishing.
