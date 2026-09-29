# Project 11 - A/B Test Analysis for a Subscription Fitness App

Evaluate a redesigned onboarding flow with **hypothesis tests and
confidence intervals**: significance test, segment forest plot, retention
ladder, and a power-planning view that says what the experiment could and
could not detect.

SaaS project from the MIT Professional Education
"Applied AI and Data Science Program".

## What this project answers

1. Did the redesigned onboarding improve 30-day retention - and by how much,
   with what uncertainty?
2. Is the average effect real for everyone, or does it live in one segment?
3. What lift size could this experiment have detected at all (power)?

## Assumptions

- No real experiment logs were available, so `data/onboarding_ab_test.csv`
  is **synthetic demo data** (4,000 users, 50/50 randomized, seed 42).
- Primary metric is 30-day retention; revenue impact is out of scope.
- Two-sided tests at alpha 0.05; Wald confidence intervals for proportion
  differences; pooled-variance z-test for significance.
- Segments are analyzed as secondary (exploratory) - pre-registered primary
  is the overall day-30 rate.

## Folder structure

```
project_11_onboarding_ab_test/
├── README.md
├── requirements.txt
├── src/
│   ├── main.py               # runs the full analysis + saves charts
│   ├── generate_data.py      # recreates the synthetic datasource
│   └── ab_test_analysis.py   # tests, CIs, segments, power analysis
├── data/
│   ├── onboarding_ab_test.csv
│   └── DATA_DOCUMENTATION.md
├── notebook/
│   └── onboarding_ab_test.ipynb
└── outputs/                  # charts created by main.py
```

## Install prerequisites

From this folder:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the Python program

```bash
python src/main.py
```

Console output: SRM (randomization) check, overall test with CI, segment
tests, age-band check, conditional retention ladder, and power table - each
with an observation. Four charts in `outputs/`: `overall_lift.png`,
`segment_forest.png`, `retention_ladder.png`, `power_curve.png`.

## Run the notebook

```bash
jupyter notebook notebook/onboarding_ab_test.ipynb
```

## Optional: recreate the data

```bash
python src/generate_data.py
```

## Key observations (what the output means)

- **Randomization is verified first**: assignment 1,966 / 2,034 passes the
  SRM chi-square (p 0.282). Skipping this step can make any result a
  artifact of a broken split.
- **The overall result is significant**: 30-day retention 22.5% -> 27.9%,
  lift **+5.4 points (+24.2% relative)**, 95% CI [+2.8, +8.1], z 3.96,
  p ~ 0.00007 (chi-square agrees). The CI tells you the payoff could be a
  modest 2.8 points or a strong 8.1 points.
- **The average effect is a segment story**: mobile-first users +7.8 points
  (CI [+4.1, +11.4], p<0.0001); desktop +2.2 (CI crosses zero, p 0.344);
  tablet +4.3 (CI crosses zero, p 0.305). The redesign works for the
  audience it was designed for - ship mobile-targeted, not globally.
- **Mechanism from the ladder**: week-1 (+2.8) and day-14 conditional (+0.9)
  steps are small; the day-30 step (+7.5 points of day-14-retained) carries
  the effect - habit formation, not a first-session fix.
- **Power discipline**: with 2,000/arm at a 22% base rate, this test has
  only **0.32 power for a 2-point lift** - it needed ~7,051/arm. Null
  segment results for desktop/tablet are "undetected", not proven zero.

## Improvements / next steps

- Pre-register primary metric, segments, and stopping rule before the run.
- Sequential/peeking-safe monitoring if the test is read daily.
- Translate retention lift into renewal revenue before the ship decision.
- Re-run with 30k+/arm to power the 2-point segments honestly.
- Guard against novelty effects with a longer post-experiment window.
