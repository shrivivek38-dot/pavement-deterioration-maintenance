# Pavement Deterioration Modelling & Maintenance Priority Analysis

## Overview

This project analyses a large-scale pavement-condition dataset from the New Hampshire Department of Transportation (NHDOT).

The dataset contains pavement-condition observations from 2016–2024 plus the latest **CURRENT** condition layer. The project combines longitudinal condition comparison, statistical analysis, machine learning, and a transparent maintenance-priority framework.

## Dataset

### Source

New Hampshire Department of Transportation (NHDOT) Pavement Management data.

### Dataset size

- **487,234 pavement observations**
- **34 source variables**
- 2016–2024 annual layers + CURRENT layer
- Approximately 49,000 observations per recent year

Key variables include:

- IRI — International Roughness Index
- Rutting
- Cracking percentage
- AADT
- Pavement/surface type
- Functional system
- Number of lanes
- Route
- County
- Roadway characteristics

The raw source dataset is not included in the GitHub repository because of file size. A small `data/raw/README.md` can document the source and expected filename.

## Objectives

1. Characterize pavement roughness, rutting, cracking, and traffic exposure.
2. Compare network-level pavement-condition patterns across available years.
3. Match 2024 pavement sections with the CURRENT layer to estimate recent condition change.
4. Predict current IRI using historical pavement condition, traffic, and roadway characteristics.
5. Rank matched pavement sections using a Maintenance Priority Index (MPI).

## Methodology

### Data cleaning

The analysis:

- converts NHDOT `-1` measurement codes to missing values;
- parses measurement timestamps;
- normalizes section identifiers so 2024 and CURRENT records can be matched;
- retains valid pavement-condition measurements.

### Longitudinal comparison

A normalized section identifier is used to match 2024 observations with CURRENT observations.

For each matched section:

\[
D_{IRI} =
rac{IRI_{current}-IRI_{2024}}
{\Delta t}
\]

Equivalent rates are calculated for rutting and cracking where valid measurement dates are available.

### Machine learning

The project compares:

- Linear Regression
- Random Forest Regression
- Gradient Boosting Regression

The target is current IRI. Predictor variables include previous IRI, rutting, cracking, AADT, lane count, surface type, functional system, and county.

Performance is evaluated using:

- MAE
- RMSE
- R²

## Results

### Dataset scale

**487,234** pavement observations were processed.

A total of **47,640 sections** could be matched between the 2024 and CURRENT layers using the normalized section identifier.

The ML dataset contained **43,065 complete modelling observations** after required fields were available.

### Current condition

The CURRENT layer contains:

- Good: **52.47%**
- Fair: **30.43%**
- Poor: **13.52%**
- Very Poor: **1.14%**
- Unclassified/missing IRI condition: **2.44%**

### Recent deterioration

For matched 2024 → CURRENT sections:

- Median IRI change: **+1.0 IRI unit**
- Median IRI deterioration rate: approximately **+1.98 IRI units/year**
- Median rutting change: **+0.01**
- Median cracking change: **0 percentage points**

The deterioration rates are calculated only when the measurement interval is between 0.5 and 3.5 years.

### Machine-learning results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| **Random Forest** | **11.32** | **22.21** | **0.9148** |
| Gradient Boosting | 14.53 | 26.61 | 0.8778 |
| Linear Regression | 16.79 | 28.96 | 0.8552 |

The **Random Forest** model achieved the best predictive performance:

- MAE = **11.32**
- RMSE = **22.21**
- R² = **0.9148**

Random Forest feature importance was dominated by prior IRI, followed by AADT, prior rutting, county, and prior cracking.

### Maintenance priority

The Maintenance Priority Index combines normalized:

- current IRI;
- current rutting;
- current cracking;
- IRI deterioration rate;
- rutting deterioration rate;
- cracking deterioration rate.

The matched sections were classified as:

| Priority | Sections |
|---|---:|
| Low | 25,068 |
| Moderate | 11,190 |
| High | 7,993 |
| Critical | 3,389 |

The MPI is an analytical ranking framework created for this project; it is **not an official NHDOT maintenance prescription**.

## Important interpretation

The annual 2016–CURRENT summaries are network-level cross-sections and should not be interpreted as a direct deterioration trajectory for the same pavement sections.

The 2024 → CURRENT deterioration analysis is longitudinal because it explicitly matches sections.

The machine-learning model predicts current IRI from available 2024 condition and roadway variables. The results demonstrate predictive association, not causal effects.

## Repository Structure

```text
pavement-deterioration-maintenance/
│
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/
│   │   └── README.md
│   ├── matched_2024_current.csv
│   └── ml_dataset.csv
│
├── src/
│   ├── pavement_analysis.py
│   └── download_nhdot_pavement.py
│
└── results/
    ├── tables/
    └── figures/
```

## Reproducibility

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the source file at:

```text
data/raw/nhdot_pavement_condition_2016_2024.csv
```

Run:

```bash
python src/pavement_analysis.py
```

## Technologies

Python, Pandas, NumPy, Scikit-learn, Matplotlib

## Skills Demonstrated

- Pavement engineering analytics
- Large-scale data processing
- Longitudinal pavement-condition analysis
- IRI/rutting/cracking analysis
- Statistical correlation
- Regression modelling
- Random Forest
- Gradient Boosting
- Model evaluation
- Feature importance
- Maintenance prioritization
- Reproducible data-analysis workflows
