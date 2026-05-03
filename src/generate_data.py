"""
Synthetic data generator for the Thrivewell DBN project.

Generates longitudinal weekly observations for a population of students
across a 12-week semester. The structure follows a clinical measurement
framework with three components:

  1. STATIC baseline covariates (measured once at intake):
       - childhood_adversity   (ACE-10)
       - parental_mh_history   (custom intake items)
       - ses                   (socioeconomic status)

  2. HIDDEN dynamic state (what we want the DBN to infer):
       - risk_level            (Low / Medium / High, evolves weekly)
     The transition matrix is MODULATED by the static covariates,
     so students with higher adversity have stickier high-risk states.

  3. DYNAMIC weekly observations (sampled conditional on risk_level):
       Psychological:  depression (PHQ-9), anxiety (GAD-7), wellbeing (WHO-5)
       Behavioural:    sleep_quality (PSQI), substance_use
       Academic:       academic_stress
       Social:         social_connectedness (UCLA)
       Financial:      financial_stress
       Coping:         coping_rumination (DSES + Rosenberg composite)

This is synthetic data. Distributions are informed by published clinical
research patterns but the values are not real patient data.

Author: Wisdom Nana-Abena Ogbonna
"""

import numpy as np
import pandas as pd
from pathlib import Path

# Reproducibility — anyone running this script gets the same dataset
RNG = np.random.default_rng(seed=42)

# ======================================================================
# CONFIGURATION
# ======================================================================
N_STUDENTS = 500
N_WEEKS = 12

RISK_STATES = ["Low", "Medium", "High"]
LEVELS_LMH = ["Low", "Medium", "High"]


# ======================================================================
# 1. STATIC BASELINE COVARIATES
# ======================================================================
# Measured once at intake. These distributions reflect typical
# undergraduate populations.

ADVERSITY_DIST = {"Low": 0.55, "Medium": 0.30, "High": 0.15}
PARENTAL_MH_DIST = {"None": 0.65, "Some": 0.25, "Significant": 0.10}
SES_DIST = {"Low": 0.30, "Medium": 0.50, "High": 0.20}


# ======================================================================
# 2. INITIAL RISK PRIOR (modulated by static covariates)
# ======================================================================
# Base prior — used when all static covariates are at "best" levels.
BASE_INITIAL_PRIOR = {"Low": 0.78, "Medium": 0.18, "High": 0.04}


def adjust_initial_prior(adversity, parental_mh, ses):
    """
    Shift the initial risk distribution based on static covariates.
    Higher adversity / parental MH issues / lower SES → more weight on Medium/High.
    """
    prior = dict(BASE_INITIAL_PRIOR)

    # Each risk factor shifts probability mass from Low toward Medium/High
    shift = 0.0
    if adversity == "Medium": shift += 0.08
    if adversity == "High":   shift += 0.18
    if parental_mh == "Some":        shift += 0.05
    if parental_mh == "Significant": shift += 0.12
    if ses == "Medium": shift += 0.03
    if ses == "Low":    shift += 0.08

    # Move mass from Low → split 60/40 between Medium and High
    shift = min(shift, prior["Low"] - 0.05)  # don't drain Low entirely
    prior["Low"]    -= shift
    prior["Medium"] += shift * 0.6
    prior["High"]   += shift * 0.4

    return prior


# ======================================================================
# 3. TRANSITION MATRIX (modulated by static covariates)
# ======================================================================
# Base transitions assume "average" static profile.
BASE_TRANSITIONS = {
    "Low":    {"Low": 0.85, "Medium": 0.13, "High": 0.02},
    "Medium": {"Low": 0.20, "Medium": 0.65, "High": 0.15},
    "High":   {"Low": 0.05, "Medium": 0.25, "High": 0.70},
}


def adjust_transitions(adversity, parental_mh, ses):
    """
    Higher-adversity profiles → harder to recover, easier to deteriorate.
    We compute a 'risk_factor_score' in [0, 1] and use it to nudge transitions.
    """
    score = 0.0
    score += {"Low": 0.0, "Medium": 0.15, "High": 0.30}[adversity]
    score += {"None": 0.0, "Some": 0.10, "Significant": 0.20}[parental_mh]
    score += {"High": 0.0, "Medium": 0.05, "Low": 0.15}[ses]
    score = min(score, 0.5)  # cap influence

    transitions = {state: dict(probs) for state, probs in BASE_TRANSITIONS.items()}

    # Make recovery harder: from Medium/High, less probability of going Low
    recovery_penalty = score * 0.30
    transitions["Medium"]["Low"]    = max(0.05, transitions["Medium"]["Low"] - recovery_penalty)
    transitions["Medium"]["High"]  += recovery_penalty * 0.5
    transitions["Medium"]["Medium"] = 1.0 - transitions["Medium"]["Low"] - transitions["Medium"]["High"]

    transitions["High"]["Low"]    = max(0.02, transitions["High"]["Low"] - recovery_penalty * 0.5)
    transitions["High"]["Medium"] = max(0.10, transitions["High"]["Medium"] - recovery_penalty * 0.5)
    transitions["High"]["High"]   = 1.0 - transitions["High"]["Low"] - transitions["High"]["Medium"]

    # Make deterioration easier: from Low, slightly more probability of going Medium
    deterioration = score * 0.15
    transitions["Low"]["Low"]    = max(0.50, transitions["Low"]["Low"] - deterioration)
    transitions["Low"]["Medium"] += deterioration * 0.8
    transitions["Low"]["High"]    = 1.0 - transitions["Low"]["Low"] - transitions["Low"]["Medium"]

    return transitions


# ======================================================================
# 4. EMISSION DISTRIBUTIONS  P(observation | risk_level)
# ======================================================================
# Each is a dict: {risk_level: {observation_value: probability}}

EMISSIONS = {
    # PSYCHOLOGICAL ─────────────────────────────────────────────────
    "depression": {  # PHQ-9 cut-offs
        "Low":    {"Low": 0.75, "Medium": 0.20, "High": 0.05},
        "Medium": {"Low": 0.25, "Medium": 0.55, "High": 0.20},
        "High":   {"Low": 0.05, "Medium": 0.25, "High": 0.70},
    },
    "anxiety": {  # GAD-7 cut-offs
        "Low":    {"Low": 0.70, "Medium": 0.25, "High": 0.05},
        "Medium": {"Low": 0.25, "Medium": 0.50, "High": 0.25},
        "High":   {"Low": 0.05, "Medium": 0.30, "High": 0.65},
    },
    "wellbeing": {  # WHO-5; HIGH wellbeing ↔ LOW risk
        "Low":    {"Low": 0.05, "Medium": 0.25, "High": 0.70},
        "Medium": {"Low": 0.25, "Medium": 0.55, "High": 0.20},
        "High":   {"Low": 0.70, "Medium": 0.25, "High": 0.05},
    },

    # BEHAVIOURAL ───────────────────────────────────────────────────
    "sleep_quality": {  # PSQI; categories: Good / Fair / Poor
        "Low":    {"Good": 0.65, "Fair": 0.28, "Poor": 0.07},
        "Medium": {"Good": 0.25, "Fair": 0.50, "Poor": 0.25},
        "High":   {"Good": 0.08, "Fair": 0.32, "Poor": 0.60},
    },
    "substance_use": {  # categories: None / Some / Frequent
        "Low":    {"None": 0.75, "Some": 0.22, "Frequent": 0.03},
        "Medium": {"None": 0.50, "Some": 0.40, "Frequent": 0.10},
        "High":   {"None": 0.30, "Some": 0.45, "Frequent": 0.25},
    },

    # ACADEMIC ──────────────────────────────────────────────────────
    "academic_stress": {
        "Low":    {"Low": 0.55, "Medium": 0.35, "High": 0.10},
        "Medium": {"Low": 0.20, "Medium": 0.50, "High": 0.30},
        "High":   {"Low": 0.05, "Medium": 0.30, "High": 0.65},
    },

    # SOCIAL ────────────────────────────────────────────────────────
    "social_connectedness": {  # UCLA; HIGH connectedness ↔ LOW risk
        "Low":    {"Low": 0.05, "Medium": 0.25, "High": 0.70},
        "Medium": {"Low": 0.30, "Medium": 0.50, "High": 0.20},
        "High":   {"Low": 0.65, "Medium": 0.25, "High": 0.10},
    },

    # FINANCIAL ─────────────────────────────────────────────────────
    "financial_stress": {
        "Low":    {"Low": 0.60, "Medium": 0.30, "High": 0.10},
        "Medium": {"Low": 0.30, "Medium": 0.50, "High": 0.20},
        "High":   {"Low": 0.15, "Medium": 0.40, "High": 0.45},
    },

    # COPING ────────────────────────────────────────────────────────
    "coping_rumination": {  # categories: Adaptive / Mixed / Maladaptive
        "Low":    {"Adaptive": 0.65, "Mixed": 0.30, "Maladaptive": 0.05},
        "Medium": {"Adaptive": 0.25, "Mixed": 0.55, "Maladaptive": 0.20},
        "High":   {"Adaptive": 0.05, "Mixed": 0.35, "Maladaptive": 0.60},
    },
}


# ======================================================================
# HELPER
# ======================================================================
def sample_from_dist(dist: dict) -> str:
    """Sample a category given a {category: probability} dictionary."""
    categories = list(dist.keys())
    probabilities = list(dist.values())
    # Normalise just in case rounding errors creep in
    total = sum(probabilities)
    probabilities = [p / total for p in probabilities]
    return RNG.choice(categories, p=probabilities)


# ======================================================================
# CORE: simulate one student
# ======================================================================
def simulate_student(student_id: int) -> list[dict]:
    """Generate one student's complete record: static covariates + 12-week trajectory."""

    # --- 1. Sample static baseline covariates (measured once at intake)
    adversity   = sample_from_dist(ADVERSITY_DIST)
    parental_mh = sample_from_dist(PARENTAL_MH_DIST)
    ses         = sample_from_dist(SES_DIST)

    # --- 2. Build student-specific initial prior and transition matrix
    initial_prior = adjust_initial_prior(adversity, parental_mh, ses)
    transitions   = adjust_transitions(adversity, parental_mh, ses)

    # --- 3. Sample initial hidden risk
    current_risk = sample_from_dist(initial_prior)

    # --- 4. Generate weekly observations
    rows = []
    for week in range(1, N_WEEKS + 1):
        row = {
            "student_id": student_id,
            "week": week,
            # Static covariates (repeated each row for easy filtering — they don't change)
            "childhood_adversity": adversity,
            "parental_mh_history": parental_mh,
            "ses": ses,
            # Hidden ground truth (held out from the model at inference time)
            "risk_level": current_risk,
            # Dynamic observations
            "depression":           sample_from_dist(EMISSIONS["depression"][current_risk]),
            "anxiety":              sample_from_dist(EMISSIONS["anxiety"][current_risk]),
            "wellbeing":            sample_from_dist(EMISSIONS["wellbeing"][current_risk]),
            "sleep_quality":        sample_from_dist(EMISSIONS["sleep_quality"][current_risk]),
            "substance_use":        sample_from_dist(EMISSIONS["substance_use"][current_risk]),
            "academic_stress":      sample_from_dist(EMISSIONS["academic_stress"][current_risk]),
            "social_connectedness": sample_from_dist(EMISSIONS["social_connectedness"][current_risk]),
            "financial_stress":     sample_from_dist(EMISSIONS["financial_stress"][current_risk]),
            "coping_rumination":    sample_from_dist(EMISSIONS["coping_rumination"][current_risk]),
        }
        rows.append(row)

        # Transition risk for next week
        current_risk = sample_from_dist(transitions[current_risk])

    return rows


# ======================================================================
# MAIN
# ======================================================================
def main():
    print(f"Generating data for {N_STUDENTS} students across {N_WEEKS} weeks...")
    print(f"Variables: 3 static + 9 dynamic observed + 1 hidden risk state\n")

    all_rows = []
    for student_id in range(1, N_STUDENTS + 1):
        all_rows.extend(simulate_student(student_id))

    df = pd.DataFrame(all_rows)

    # Save
    output_path = Path(__file__).parent.parent / "data" / "synthetic_student_wellbeing.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    # ── Sanity checks ──
    print(f"Generated {len(df):,} rows ({N_STUDENTS} students × {N_WEEKS} weeks)")
    print(f"Saved to: {output_path}\n")

    print("First 5 rows (transposed for readability):")
    print(df.head(5).T.to_string())
    print()

    print("Static covariate distributions:")
    for col in ["childhood_adversity", "parental_mh_history", "ses"]:
        # one row per student for static columns
        static = df.drop_duplicates("student_id")[col].value_counts(normalize=True).round(3)
        print(f"  {col}: {dict(static)}")
    print()

    print("Overall risk-level distribution (across all student-weeks):")
    print(df["risk_level"].value_counts(normalize=True).round(3))
    print()

    print("Sanity check — risk distribution by adversity level:")
    print(pd.crosstab(df["childhood_adversity"], df["risk_level"], normalize="index").round(3))


if __name__ == "__main__":
    main()