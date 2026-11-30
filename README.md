# Colour-Blind Checker 

An image-based accessibility tool for categorical charts. It evaluates whether chart colours remain distinguishable for people with colour vision deficiencies and, when beneficial, recolours the chart using a colour-blind-friendly palette.


## Overview

CVD Checker accepts PNG and JPG chart images and processes them through four stages:

1. **Chart detection:** Determines whether the input is a chart within the supported scope.
2. **Colour extraction:** Identifies categorical colours, groups similar colours, and filters background and blended pixels.
3. **Accessibility evaluation:** Simulates protanopia, deuteranopia, and tritanopia using the Machado et al. (2009) model, then calculates accessibility scores.
4. **Recolouring:** Proposes an alternative palette based on Okabe–Ito and evaluates the result. Recolouring is retained only if the average accessibility score improves by at least 10 points.

The tool is available through a **Streamlit dashboard** and a **command-line interface (CLI)**.

## Features

- Chart detection and validation with explanations for rejected or unsupported images.
- Extraction and grouping of categorical colours.
- Simulation of three types of colour vision deficiency:
  - **Protanopia:** Red-cone deficiency.
  - **Deuteranopia:** Green-cone deficiency.
  - **Tritanopia:** Blue-cone deficiency.
- Accessibility scores from 0 to 100 for each simulation, along with an average score.
- Alternative palette recommendations based on Okabe–Ito.
- Conditional recolouring with a minimum improvement requirement.
- Before-and-after comparisons of the original and recoloured charts.
- Streamlit dashboard and CLI interfaces.


## Supported Input

| Property | Supported scope |
|---|---|
| Image formats | PNG, JPG, JPEG |
| Chart types | Categorical charts, such as bar, line, scatter, pie, and stacked bar charts |
| Category colours | 2–7 distinct colours |

Photographs, grayscale images, continuous colour scales, and charts outside the supported scope may be rejected or reported as unsupported.

**PNG is recommended** because JPEG compression can introduce colour variations that make category-colour extraction less reliable.

## Accessibility Scoring

For each colour vision deficiency simulation, the score is based on the smallest pairwise CIEDE2000 colour difference:

\[
S = 100 \times \min\left(\frac{\Delta E_{\text{worst}}}{15}, 1\right)
\]

The score is capped at 100.

| Score | Interpretation |
|---:|---|
| 80–100 | Good |
| 50–79 | Marginal |
| Below 50 | Poor |

A chart is considered already readable when its average score is at least 80 and no individual simulation score is below 50. Otherwise, recolouring may be considered.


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
└── results/                               ## Evaluation summaries, tables and plots
```

### 1. Clone the repository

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

See [`data/README.md`](data/README.md) for dataset and corpus information.




