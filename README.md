# Titanic Survival Analysis — Week 4 Final Project

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Snehasish3000/beeskilled-week4-titanic-survival-analysis/blob/main/titanic_survival_analysis.ipynb)

Exploratory data analysis, feature engineering, statistical hypothesis testing, and executive reporting on passenger survival patterns in the Titanic dataset (`n = 891`).

## Project Overview

- **Author:** Snehasish Das (B.Tech CSE — AI & ML, Final Year, Ghani Khan Choudhury Institute of Engineering and Technology, Malda)
- **Program:** BeeSkilled — Data Science with Python (25/12/2026 to 05/02/2027)
- **Registration No.:** `17-01-45-0071154`
- **Assignment:** Week 4 — Final Data Analysis Project: Analyze Titanic Dataset and Find Survival Insights
- **Repository:** [github.com/Snehasish3000/beeskilled-week4-titanic-survival-analysis](https://github.com/Snehasish3000/beeskilled-week4-titanic-survival-analysis)

## Deliverables

- **Jupyter Notebook:** [`titanic_survival_analysis.ipynb`](titanic_survival_analysis.ipynb)
- **Standalone Analysis Script:** [`titanic_survival_analysis.py`](titanic_survival_analysis.py)
- **5-Minute Executive PDF Report:** [`report/Titanic_Survival_Analysis_Report.pdf`](report/Titanic_Survival_Analysis_Report.pdf)
- **PDF Report Generator:** [`generate_report.py`](generate_report.py)

## Key Findings

Across `891` passengers (`12` columns, `0` duplicate rows), `342` survived (`38.38%`) and `549` did not survive (`61.62%`). Survival was strongly associated with passenger sex, social title, ticket class, cabin record availability, fare paid, and family group size.

### Survival Breakdown by Primary Factors

| Factor | Segment | Survived / Total | Survival Rate |
| :--- | :--- | :---: | :---: |
| **Overall** | All Passengers | 342 / 891 | 38.38% |
| **Sex** | Female | 233 / 314 | 74.20% |
| **Sex** | Male | 109 / 577 | 18.89% |
| **Pclass** | 1st Class | 136 / 216 | 62.96% |
| **Pclass** | 2nd Class | 87 / 184 | 47.28% |
| **Pclass** | 3rd Class | 119 / 491 | 24.24% |
| **Pclass x Sex** | 1st Class Female | 91 / 94 | 96.81% |
| **Pclass x Sex** | 2nd Class Female | 70 / 76 | 92.11% |
| **Pclass x Sex** | 3rd Class Female | 72 / 144 | 50.00% |
| **Pclass x Sex** | 1st Class Male | 45 / 122 | 36.89% |
| **Pclass x Sex** | 2nd Class Male | 17 / 108 | 15.74% |
| **Pclass x Sex** | 3rd Class Male | 47 / 347 | 13.54% |
| **TitleGroup** | Mrs | 100 / 126 | 79.37% |
| **TitleGroup** | Miss | 130 / 185 | 70.27% |
| **TitleGroup** | Master | 23 / 40 | 57.50% |
| **TitleGroup** | Rare | 8 / 23 | 34.78% |
| **TitleGroup** | Mr | 81 / 517 | 15.67% |
| **HasCabin** | Cabin Recorded | 136 / 204 | 66.67% |
| **HasCabin** | Cabin Missing | 206 / 687 | 29.99% |
| **IsAlone** | Traveling with Family | 179 / 354 | 50.56% |
| **IsAlone** | Traveling Alone | 163 / 537 | 30.35% |
| **Embarked** | Cherbourg (C) | 93 / 168 | 55.36% |
| **Embarked** | Queenstown (Q) | 30 / 77 | 38.96% |
| **Embarked** | Southampton (S) | 217 / 644 | 33.70% |
| **Embarked** | Missing (NaN) | 2 / 2 | 100.00% |
| **Fare Quartile** | Q1 (<= 7.91) | 44 / 223 | 19.73% |
| **Fare Quartile** | Q2 (7.91 - 14.45) | 68 / 224 | 30.36% |
| **Fare Quartile** | Q3 (14.45 - 31.00) | 101 / 222 | 45.50% |
| **Fare Quartile** | Q4 (> 31.00) | 129 / 222 | 58.11% |
| **AgeGroup (n=714)** | Child (0-12) | 40 / 69 | 57.97% |
| **AgeGroup (n=714)** | Teen (13-18) | 30 / 70 | 42.86% |
| **AgeGroup (n=714)** | Young Adult (19-35) | 137 / 358 | 38.27% |
| **AgeGroup (n=714)** | Adult (36-60) | 78 / 195 | 40.00% |
| **AgeGroup (n=714)** | Senior (61-80) | 5 / 22 | 22.73% |

### Additional Quantitative Highlights

- **Missingness Profile:** `Cabin` has `687` missing values (`77.10%`); `Age` has `177` missing values (`19.87%`), heavily skewed toward 3rd class (`29.2%` of 3rd-class females and `27.1%` of 3rd-class males vs. `2.6%` of 2nd-class females); `Embarked` has `2` missing values (`0.22%`, both 1st-class female survivors sharing Ticket `113572` and Cabin `B28`).
- **Family Size Non-Linearity:** Small families of `2` to `4` members had the highest survival rates (`55.28%`, `57.84%`, and `72.41%`), whereas solo travelers survived at `30.35%` (`163/537`) and very large families (`8` and `11` members) recorded `0.00%` survival (`0/6` and `0/7`).
- **Fare & Age Distributions:** Survivors paid a mean fare of `48.40` (median `26.00`, std `66.60`, max `512.33`) compared to `22.12` (median `10.50`, std `31.39`, max `263.00`) for non-survivors. Among non-null ages (`n = 714`), survivors had a mean age of `28.34` (median `28.00`, std `14.95`) vs. `30.63` (median `28.00`, std `14.17`) for non-survivors. All `15` zero-fare records (`Fare == 0.0`) were retained and audited.

### Statistical Hypothesis Tests (`alpha = 0.05`)

| Feature | Test | Sample Size (`n`) | Statistic | DOF | p-value | Result |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `TitleGroup` | Chi-Square | 891 | 288.12 | 4 | 3.958e-61 | Significant |
| `Sex` | Chi-Square | 891 | 260.72 | 1 | 1.197e-58 | Significant |
| `Pclass` | Chi-Square | 891 | 102.89 | 2 | 4.549e-23 | Significant |
| `HasCabin` | Chi-Square | 891 | 87.94 | 1 | 6.742e-21 | Significant |
| `IsAlone` | Chi-Square | 891 | 36.00 | 1 | 1.973e-09 | Significant |
| `Embarked` | Chi-Square | 889 | 26.49 | 2 | 1.770e-06 | Significant |
| `Fare` | Mann-Whitney U | 891 | 129,951.5 | - | 4.553e-22 | Significant |
| `Age` | Mann-Whitney U | 714 | 57,682.0 | - | 0.1605 | Not Significant |

## Visual Previews

### 1. Missingness Profile and Overall Survival
![Missingness and Overall Survival](outputs/charts/01_missingness_and_overall_survival.png)

### 2. Survival by Sex, Passenger Class, and Pclass x Sex Interaction
![Survival by Sex and Pclass](outputs/charts/02_survival_by_sex_and_pclass.png)

### 3. Age Distribution and Log-Scaled Fare by Class and Survival
![Survival by Age and Fare](outputs/charts/03_survival_by_age_and_fare.png)

### 4. Survival by Social Title Group and Family Size
![Survival by Title and Family Size](outputs/charts/04_survival_by_title_and_family.png)

### 5. Survival by Cabin Record Availability and Embarkation Port
![Survival by Cabin and Embarked](outputs/charts/05_survival_by_cabin_and_embarked.png)

### 6. Survival by Fare Quartile and Age Group
![Survival by Fare Quartile and Age Group](outputs/charts/06_fare_quartile_and_agegroup_survival.png)

## Project Structure

```text
beeskilled-week4-titanic-survival-analysis/
|-- Titanic-Dataset.csv
|-- titanic_survival_analysis.ipynb
|-- titanic_survival_analysis.py
|-- generate_report.py
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- outputs/
|   |-- cleaned_titanic.csv
|   |-- survival_summary_tables.csv
|   |-- hypothesis_tests_summary.csv
|   `-- charts/
|       |-- 01_missingness_and_overall_survival.png
|       |-- 02_survival_by_sex_and_pclass.png
|       |-- 03_survival_by_age_and_fare.png
|       |-- 04_survival_by_title_and_family.png
|       |-- 05_survival_by_cabin_and_embarked.png
|       `-- 06_fare_quartile_and_agegroup_survival.png
`-- report/
    `-- Titanic_Survival_Analysis_Report.pdf
```

## Setup and Execution

### Windows (PowerShell / VS Code)

```powershell
git clone https://github.com/Snehasish3000/beeskilled-week4-titanic-survival-analysis.git
cd beeskilled-week4-titanic-survival-analysis
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python titanic_survival_analysis.py
python generate_report.py
```

### Linux / macOS

```bash
git clone https://github.com/Snehasish3000/beeskilled-week4-titanic-survival-analysis.git
cd beeskilled-week4-titanic-survival-analysis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python titanic_survival_analysis.py
python generate_report.py
```

### Jupyter Notebook / Google Colab

- **Local Jupyter:** Launch `jupyter notebook titanic_survival_analysis.ipynb` from the repository root and run all cells.
- **Google Colab:** Click the **Open in Colab** badge at the top of this README. If `Titanic-Dataset.csv` is not already in the Colab working directory, the first data-loading cell prompts for a file upload automatically.
