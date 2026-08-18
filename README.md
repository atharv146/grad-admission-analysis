# Predicting Graduate Admission Likelihood, and Why It Doesn't Generalize to U.S. Undergraduate Admissions

**One-line problem statement:** this project trains and compares four ML models on a public graduate-school admissions dataset, then argues, with evidence instead of just a disclaimer, why no version of this project can responsibly predict U.S. undergraduate admissions, because no dataset that would let it exists.

That second half is not an afterthought. It's the actual point. See [Limitations](#limitations-the-most-important-section-in-this-readme) below, which carries equal weight to the modeling results, not six-point font at the bottom.

## How to run this

You need Python 3 installed. Open Terminal and run these commands one at a time, in order, from inside this project folder.

```bash
cd grad-admission-analysis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/download_data.py
python run_analysis.py
```

What each line actually does:

1. `cd grad-admission-analysis` moves your terminal into the project folder. If you get "no such file or directory," you're not in the right place; use `cd` to navigate to wherever you saved this folder first.
2. `python3 -m venv .venv` creates a private Python environment just for this project, so its packages don't collide with anything else on your computer. You only need to run this once, ever.
3. `source .venv/bin/activate` turns that environment on for your current terminal window. You'll know it worked because your prompt will now start with `(.venv)`. **You have to run this line every single time you open a new terminal window to work on this project**, it does not stay on permanently. This is the step people forget, and it's almost always why a script that worked yesterday suddenly says "command not found."
4. `pip install -r requirements.txt` downloads all the packages the code needs (scikit-learn, XGBoost, SHAP, etc). Only needed once, right after step 2.
5. `python src/download_data.py` downloads the actual data files. Only needed once.
6. `python run_analysis.py` runs the whole project: trains all four models, makes all the charts, saves everything. This is the command you'll re-run most often. It takes under a minute.

**If your terminal says something like "python: command not found" or "python is not recognized":** it almost always means step 3 didn't run in that terminal window. Run `source .venv/bin/activate` again and check that your prompt shows `(.venv)` before trying `python` again. Outside of that activated environment, this Mac only has a `python3` command, not a plain `python` one, so typing `python` on its own will fail until the virtual environment is turned on.

To see the interactive demo app instead:

```bash
streamlit run app/streamlit_app.py
```

(Also requires the `(.venv)` environment to be active first.)

## What this project actually is

In plain terms: this is a machine learning project built to show real, defensible technique on a college application, not a tool that predicts anyone's real chances anywhere.

**The data:** a real, public dataset of about 500 people who applied to graduate school, with their test scores (GRE, TOEFL), undergrad GPA, recommendation letter strength, and whether research experience, alongside a "chance of admit" number for each of them. This is graduate school data from international applicants, not U.S. undergraduate admissions. That distinction is the whole second half of the project, explained below.

**The model:** not one model, four of them, trained on the same data and compared head to head: a simple linear regression, a random forest, XGBoost, and a small neural network. The project reports how each one actually performed instead of just picking a favorite and hiding the rest, and it explains which one won and why.

**The app:** a small, optional interactive webpage (built with a tool called Streamlit) where you can move sliders for GRE score, GPA, and so on, and watch the trained model spit out a number. It exists purely as a demo of the model working, with a big warning banner on it saying clearly that it is not a chancing tool.

**The README (this file):** the explanation that ties it all together for anyone looking at the project, including recruiters, admissions readers, or an interviewer, laid out as: what the project claims, the data it uses and why, how the models were tested, the actual results table, what a couple of extra analyses (SHAP and calibration) found, and then a limitations section explaining honestly why this can't and shouldn't be used to predict real U.S. college admissions.

## Why this dataset, and not a U.S. undergrad one

There is no clean, individual-level, real-outcome, publicly available dataset for U.S. undergraduate admissions. That's checkable three ways:

1. **The Kaggle "Graduate Admission 2" dataset used here is real, but it isn't U.S. undergrad data.** It's graduate-school admissions for an international-applicant population (GRE, TOEFL, CGPA), a different country, different population, different scoring scale, and a different admissions process.
2. **The U.S. Department of Education's own College Scorecard API, the most authoritative public source there is, publishes only aggregate, institution-level data**, by design, for privacy. No applicant-level accept/reject label exists in it.
3. **Even Opportunity Insights' Mobility Report Cards** (Chetty et al., Harvard/NBER), which link IRS tax records to college outcomes for over 30 million students, about as rigorous and well-resourced as this kind of research gets, only publish results at the **college x parental-income-bracket** level. Never an individual student. The version used in this project's evidence analysis confirms it concretely: college-level rows, not applicant-level ones.

The conclusion this project draws, and states plainly: **if a team with IRS-linked records on 30 million people can't publish individual-level admissions data, a project built on a Kaggle CSV can't either.** That absence is real, it's evidence-backed, and it's a big part of why this README exists in the shape it does.

## Datasets and attribution

| Dataset | Used for | Source |
|---|---|---|
| **Graduate Admission 2** (Mohan S Acharya): 500 rows, 7 features, continuous "Chance of Admit" target | All model training in this project | [Kaggle](https://www.kaggle.com/datasets/mohansacharya/graduate-admissions) |
| **Mobility Report Cards** (Chetty, Friedman, Saez, Turner, Yagan; Opportunity Insights / Harvard / NBER): college x parent-income-quintile mobility outcomes, and college characteristics (SAT averages, rejection rates) | Evidence for the limitations section, and one small secondary analysis. **Never used for prediction.** | [opportunityinsights.org/data](https://opportunityinsights.org/data/) (pulled directly, `mrc_table2.csv` + `mrc_table10.csv`); also mirrored on [Kaggle](https://www.kaggle.com/datasets/samsonqian/college-admissions) |

Run `python src/download_data.py` to fetch both.

## Modeling approach

Four models, trained and evaluated identically so the comparison is fair:

- **Linear Regression**, the baseline. If a fancier model can't beat this, the fancier model isn't earning its complexity.
- **Random Forest**
- **XGBoost**
- **Small Neural Network** (MLP, two hidden layers)

All four predict the same continuous **"Chance of Admit"** label (not a binary accept/reject; the dataset doesn't have one). Two metric families come from the same predictions:

- **Regression metrics** (RMSE, MAE, R²) on the raw continuous prediction, since that's what the label actually is.
- **Classification metrics** (accuracy, precision, recall, F1, ROC-AUC) after binarizing both the true label and the prediction at 0.5, the more familiar framing for a "would I get in" tool.

**Methodology:** an 80/20 train/test split (stratified on the binarized label), 5-fold cross-validation on the training split for a stability check, and every number reported below is from the **held-out test set** the models never saw during training or CV.

## Results: all four models, not just the winner

| Model | CV RMSE (mean ± std) | Test RMSE | Test MAE | Test R² | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| **Linear Regression** | 0.0595 ± 0.0060 | **0.0629** | **0.0460** | **0.7949** | 0.95 | 0.949 | 1.000 | 0.974 | **0.932** |
| XGBoost | 0.0632 ± 0.0039 | 0.0675 | 0.0487 | 0.7641 | 0.93 | 0.939 | 0.989 | 0.963 | 0.914 |
| Random Forest | 0.0628 ± 0.0053 | 0.0698 | 0.0498 | 0.7478 | 0.95 | 0.949 | 1.000 | 0.974 | 0.902 |
| Neural Network (MLP) | 0.0790 ± 0.0024 | 0.0738 | 0.0540 | 0.7185 | 0.94 | 0.949 | 0.989 | 0.968 | 0.909 |

*(Regenerate with `python run_analysis.py`; full precision in `results/results_table.csv`.)*

**The honest finding: plain Linear Regression wins.** On a small (around 500 row), mostly-linear, low-noise dataset like this one, the extra flexibility of a random forest, gradient boosting, or a neural net buys nothing, and slightly overfits relative to the simplest possible model. That's a real result worth stating, not a disappointing one to explain away: knowing when *not* to reach for a bigger model is exactly the judgment this comparison exists to demonstrate.

![Model comparison](figures/model_comparison.png)

## SHAP: what's actually driving the prediction

![SHAP summary](figures/shap_summary.png)

**CGPA dominates**, by a wide margin, followed by GRE and TOEFL scores. SOP and University Rating contribute the least. This matches domain expectations (CGPA is the single strongest signal in most graduate admissions data) and is a useful sanity check in itself: a SHAP plot that *didn't* rank CGPA first would be reason to suspect a bug before trusting anything else.

## Calibration: does a "70% chance" mean about 70% observed?

![Calibration curve](figures/calibration_curve.png)

**No, the model is systematically under-confident relative to what actually happens.** Applicants the model scores around 0.55 to 0.65 are observed admitted (at or above the 0.5 threshold) roughly 65 to 95% of the time in the held-out set, well above the diagonal. Two things explain this, and both matter for reading the result correctly:

1. **The dataset's label is itself compressed and skewed.** 92 to 93% of applicants sit above the 0.5 threshold, so almost any reasonably-ordered score already predicts "admit" correctly most of the time, which pulls the calibration curve upward.
2. This is exactly the failure mode that matters in the real world: **a miscalibrated chancing tool is precisely how a confidently-wrong number reaches a nervous applicant.** A tool that's *directionally* right (better CGPA leads to a higher score) can still be *numerically* wrong about what a specific percentage means, and a student reading "62%" has no way to know which one they're getting.

## Limitations (the most important section in this README)

This is not a caveat tacked onto the end. It's the actual intellectual content of the project.

**1. Domain mismatch, specifically.** Different country, different applicant population (international graduate applicants vs. U.S. high schoolers), different scoring scales (GRE/CGPA vs. SAT/GPA), and a different admissions process: numbers-driven graduate admissions vs. holistic U.S. undergraduate review, where two files with identical stats routinely get different outcomes.

**2. Self-report and survivorship bias.** This dataset's features are self-reported by past applicants, with no way to check them against a source of truth, and by construction it only contains people who applied, not everyone who considered applying. Note in fairness: CollegeVine's and Scoir's own data science teams, with years of head start and far more data than this project will ever have, haven't fully solved this either.

**3. The data-availability argument.** See [Why this dataset, and not a U.S. undergrad one](#why-this-dataset-and-not-a-us-undergrad-one) above, with all three citations. This is the part most comparable "predict my admission with ML" student projects skip entirely, and it's the part built to survive a technical interviewer's follow-up question rather than fold under it.

**4. What would actually be required to do this responsibly.** A large individual-level dataset with genuine (not self-reported) outcomes, regular retraining as admissions criteria shift year to year, and validation this project's scale cannot provide. This project doesn't clear that bar, and says so directly. That's the difference between a research-minded project and a project trying to pass off a demo as more than it is.

**5. The secondary evidence analysis reinforces this from a different angle:**

![Evidence: selectivity vs income access](figures/evidence_selectivity_vs_income_access.png)

Across 954 U.S. colleges with both figures published (Opportunity Insights' Mobility Report Cards), a college's average SAT score correlates at **r = -0.52** with the share of its students from bottom-income-quintile families: the most selective decile draws about 4% of its class from that bracket, the least selective decile about 17%. This is **college-level, descriptive, and says nothing about any individual applicant**, which is exactly the point. It's the finest-grained public view of this relationship that exists, from a team with vastly more data than this project, and it still stops well short of what an individual-level chancing tool would need.

## What this project deliberately does not do

- It does not predict U.S. undergraduate admission for any real applicant.
- The demo app is grad-school/international-applicant only, and says so on every screen.
- Nothing here should inform a real college application decision.

## Repo structure

```
grad-admission-analysis/
├── README.md
├── requirements.txt
├── run_analysis.py              one command, runs everything end to end
├── src/
│   ├── download_data.py         fetches both datasets from their primary sources
│   ├── data.py                  load + split the modeling dataset
│   ├── models.py                the 4 model pipelines
│   ├── evaluate.py              CV + held-out evaluation, both metric families
│   ├── visuals.py               model comparison, SHAP, calibration, correlation heatmap
│   └── evidence_analysis.py     the Opportunity Insights secondary analysis
├── app/
│   └── streamlit_app.py         optional interactive demo
├── data/                        not stored in this repo, created by download_data.py
├── figures/                     the charts shown in this README
└── results/
    └── results_table.csv
```
