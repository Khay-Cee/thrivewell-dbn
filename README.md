# Thrivewell DBN - Student Mental Health Risk Modelling

A **Dynamic Bayesian Network (DBN)** that infers a hidden weekly mental-health
risk state from longitudinal student well-being data, producing interpretable
**probabilistic risk scores** suitable for clinical review by a school
psychologist.

This repository contains the modelling foundation for **Thrivewell**, an
AI-powered mental-health support system for university students. The model is
trained and evaluated on **synthetic data**; the contribution here is the
modelling architecture and inference pipeline, not clinical performance claims.

---

## 1. The problem

University students are at high and rising risk of mental-health decline. Most
campus support systems are **reactive** — students get help only after they
self-refer, by which point distress is often advanced. The question driving
this project is:

> Given weekly check-ins on sleep, mood, social engagement, academic stress,
> and other clinical signals, can we **infer a student's hidden risk state
> over time** with enough confidence that a counsellor could intervene
> *before* a crisis?

A simple classifier can score a single week, but it cannot reason about
**trajectories**. A Dynamic Bayesian Network can.

---

## 2. Why a DBN?

A DBN models the joint distribution of variables that evolve over time, by
encoding two pieces of structure:

- **Within each week:** the hidden risk state generates the observable signs
  (depression, anxiety, sleep, etc.).
- **Across weeks:** this week's risk depends on last week's risk - the
  **Markov property**, which lets the model reason about momentum rather than
  snapshots.

The model also conditions risk on **static baseline covariates** measured once
at intake (childhood adversity, parental mental-health history,
socioeconomic status). These act as confounders that modulate the transition
probabilities, so a student with high adversity has a stickier high-risk state
than one without — explicitly accounting for the demographic factors that
otherwise become hidden biases in healthcare AI.

### Variables modelled (13 total)

| Group | Variables | Source instruments |
|---|---|---|
| **Static** (intake) | childhood adversity, parental MH history, SES | ACE-10, custom intake items |
| **Hidden** (weekly) | risk_level ∈ {Low, Medium, High} | (latent) |
| **Dynamic** (weekly) | depression, anxiety, well-being | PHQ-9, GAD-7, WHO-5 |
|  | sleep quality, substance use | PSQI, Likert |
|  | academic stress | Likert |
|  | social connectedness | UCLA short form |
|  | financial stress | Likert |
|  | coping / rumination | DSES + Rosenberg composite |

### Graph structure

```
                    STATIC (measured once at intake)
            ┌───────────────────────────────────────────┐
            │  childhood_adversity                       │
            │  parental_mh_history     ─┐                │
            │  ses                      │                │
            └───────────────────────────┼────────────────┘
                                         │
                                         ▼
                              ┌─────────────────────┐
                              │   risk_level (t)    │  ← hidden state
                              └─────────────────────┘
                                         │
                                         ▼
            ┌─────────────────────────────────────────────┐
            │           DYNAMIC (weekly observations)      │
            │  depression, anxiety, wellbeing,             │
            │  sleep_quality, substance_use,               │
            │  academic_stress, social_connectedness,      │
            │  financial_stress, coping_rumination         │
            └──────────────────────────────────────────────┘

                  risk_level(t) ────► risk_level(t+1)
```

---

## 3. Repository structure

```
thrivewell-dbn/
├── data/                              # generated artefacts (CSVs, models, figures)
│   ├── synthetic_student_wellbeing.csv
│   ├── trained_dbn.pkl
│   ├── risk_scores.csv
│   ├── risk_trajectories.png
│   └── risk_heatmap.png
├── src/
│   ├── generate_data.py               # synthetic data generator
│   ├── dbn_model.py                   # DBN graph structure
│   ├── train_model.py                 # MLE parameter learning
│   ├── run_inference.py               # unrolling + smoothed inference
│   └── visualise.py                   # figures
├── notebooks/                         # exploratory work
├── requirements.txt
└── README.md
```

---

## 4. Reproducing the results

**Requirements:** Python 3.10+ with `pgmpy`, `pandas`, `numpy`, `matplotlib`,
`seaborn`, `scikit-learn`. Install with:

```bash
python -m venv venv
source venv/Scripts/activate          # Windows / Git Bash
# source venv/bin/activate            # macOS / Linux
pip install -r requirements.txt
```

Then run the pipeline end-to-end:

```bash
python src/generate_data.py     # creates synthetic_student_wellbeing.csv (500 students × 12 weeks)
python src/train_model.py       # learns CPTs via Maximum Likelihood Estimation
python src/run_inference.py     # produces risk_scores.csv for 5 illustrative students
python src/visualise.py         # produces the figures below
```

The data generator is seeded (`seed=42`), so results are deterministic.

---

## 5. Results

The model recovers the hidden risk trajectories from the observed evidence
with high accuracy. Two views below.

### Per-student trajectories

Each panel shows the model's posterior `P(risk_level)` over 12 weeks for one
student, with the (held-out) ground-truth risk overlaid as a dashed line.

![Risk trajectories](data/risk_trajectories.png)

Notice the three students whose true risk transitions mid-semester
(students 429, 317, 9). In each case, the model picks up the shift at the
**transition week** with a strong P(Medium) signal, then locks into P(High)
the following week — exactly the kind of early-warning behaviour a clinical
alerting system needs.

### Concern heatmap

P(High Risk) for each student × week. The transition from white to deep red
in students 9, 317, and 429 marks the model's earliest week of clinical
concern.

![Risk heatmap](data/risk_heatmap.png)

### Why the model produces a *probability*, not a label

A school psychologist receiving these scores can:
- Set their own concern threshold based on caseload (e.g., review every
  student above 0.6, urgent review above 0.8).
- See whether the model is confident or uncertain at any given week.
- Track the *trajectory* over weeks — is risk rising, falling, or stable?

The output is a decision-support signal, not a verdict. The clinician
remains in the loop.

---

## 6. Honest caveats

1. **The data is synthetic.** Distributions are informed by published
   patterns in student mental-health research, but the values are not real
   patient data. This work demonstrates the modelling architecture and
   inference pipeline; clinical performance claims would require validation
   on a real cohort with appropriate ethical review.

2. **The posteriors are confident.** Synthetic data with strong signal
   produces sharp probabilities. On real-world data we would expect softer
   posteriors and would add Dirichlet priors during MLE fitting (Bayesian
   estimation) to avoid probabilities collapsing to exact 0 or 1.

3. **Inference is exact but slow.** I unroll the DBN to a 12-slice flat
   Bayesian Network and apply Variable Elimination. This is tractable for
   demo-scale evaluation but would not scale to thousands of students in
   production. Particle filtering or variational inference would be the
   right next step.

4. **Static covariates are repeated across slices.** pgmpy's DBN class
   models every variable as time-indexed, so static covariates are
   represented as time-invariant nodes that influence each weekly risk
   state. This is functionally equivalent to a hybrid static/dynamic model
   but slightly less elegant.

5. **A subtle data-loading bug worth flagging.** Pandas converts the literal
   string `"None"` to `NaN` by default, which silently dropped ~65% of
   students from MLE fitting in an early version. Fixed with
   `keep_default_na=False`. A reminder to inspect the cardinality of every
   learned CPD before trusting a model.

---

## 7. Future work

- Validate on a real student cohort in partnership with a university
  counselling service.
- Move to Bayesian parameter estimation with informative priors elicited
  from clinicians.
- Add a filtered (online) inference mode for real-time alerting alongside
  the current smoothed mode.
- Explore **self-explainable** architectures so that, alongside the risk
  score, the model surfaces *which observations drove this week's score*
  — the same interpretability theme the
  [6th Big Data Africa School](https://www.sarao.ac.za/researchandstudy/6th-big-data-africa-school/)
  is investigating in medical-imaging AI.

---

## Author

**Wisdom Nana-Abena Ogbonna**
Final-year BSc Statistics with Computer Science, University of Ghana
LinkedIn: [linkedin.com/in/wnao](https://www.linkedin.com/in/wnao/)
