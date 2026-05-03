"""
Learn the parameters (CPTs) of the Thrivewell DBN from synthetic data.

Pipeline:
    1. Load the long-format synthetic dataset
    2. Reshape it to wide format (one row per student, one column per
       (variable, time-slice) pair) — the format pgmpy expects
    3. Build the DBN structure (from dbn_model.py)
    4. Use Maximum Likelihood Estimation to fit the CPTs
    5. Save the fitted model to disk
    6. Print a few CPTs as a sanity check

Author: Wisdom Nana-Abena Ogbonna
"""

import pickle
from pathlib import Path

import pandas as pd
#from pgmpy.estimators import MaximumLikelihoodEstimator

from dbn_model import build_dbn_structure, STATIC_VARS, HIDDEN_VAR, OBSERVED_VARS


# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------
DATA_PATH = Path(__file__).parent.parent / "data" / "synthetic_student_wellbeing.csv"
MODEL_PATH = Path(__file__).parent.parent / "data" / "trained_dbn.pkl"

ALL_VARS = STATIC_VARS + [HIDDEN_VAR] + OBSERVED_VARS  # 13 variables


# ----------------------------------------------------------------------
# 1. RESHAPE LONG → WIDE
# ----------------------------------------------------------------------
def reshape_to_wide(df_long: pd.DataFrame) -> pd.DataFrame:
    """
    Convert long format (one row per student-week) to wide format
    (one row per student, columns = (variable, week-index)).

    pgmpy DBN expects column names as tuples: (variable_name, time_slice).
    Time slices are 0-indexed, so week 1 → slice 0, week 2 → slice 1, etc.
    """
    print("Reshaping data from long to wide format...")
    print(f"  Long format: {df_long.shape[0]:,} rows × {df_long.shape[1]} columns")

    # Convert week (1..12) to slice index (0..11)
    df = df_long.copy()
    df["slice"] = df["week"] - 1

    # Pivot: index=student_id, columns=(variable, slice), values=variable values
    wide = df.pivot(index="student_id", columns="slice", values=ALL_VARS)

    # pivot returns columns as MultiIndex (variable, slice) — exactly what pgmpy wants,
    # but we need to convert them to tuples explicitly
    wide.columns = [(var, slice_idx) for var, slice_idx in wide.columns]

    print(f"  Wide format: {wide.shape[0]:,} rows × {wide.shape[1]} columns")
    print(f"  ({len(ALL_VARS)} variables × 12 slices = {len(ALL_VARS) * 12} expected columns)")

    return wide


# ----------------------------------------------------------------------
# 2. FIT THE MODEL
# ----------------------------------------------------------------------
def fit_model(model, wide_data: pd.DataFrame):
    """Use Maximum Likelihood Estimation to fit all CPTs from the wide data."""
    print("\nFitting model parameters with Maximum Likelihood Estimation...")
    print("(This may take a moment — pgmpy is computing CPTs for every node × slice.)")

    model.fit(wide_data, estimator="MLE")

    print(f"Model fit complete. Total CPDs learned: {len(model.get_cpds())}")
    return model


# ----------------------------------------------------------------------
# 3. SANITY-CHECK A FEW CPTs
# ----------------------------------------------------------------------
def print_key_cpds(model):
    """Print a few of the most interesting CPTs to verify they look reasonable."""
    print("\n" + "=" * 70)
    print("LEARNED CONDITIONAL PROBABILITY TABLES (sample)")
    print("=" * 70)

    # 1. The transition CPT: P(risk_level(t+1) | risk_level(t))
    print("\n── Transition CPT: P(risk_level @ t+1 | risk_level @ t) ──")
    print("(This is the temporal backbone of the DBN — should show risk persistence)")
    try:
        cpd = model.get_cpds(("risk_level", 1))
        print(cpd)
    except Exception as e:
        print(f"  Could not retrieve: {e}")

    # 2. An emission CPT: P(depression | risk_level)
    print("\n── Emission CPT: P(depression @ t=0 | risk_level @ t=0) ──")
    print("(High risk → high depression should dominate)")
    try:
        cpd = model.get_cpds(("depression", 0))
        print(cpd)
    except Exception as e:
        print(f"  Could not retrieve: {e}")

    # 3. The initial risk CPT: P(risk_level | static covariates)
    print("\n── Initial-week CPT: P(risk_level @ t=0 | static covariates) ──")
    print("(Higher adversity / parental MH issues / lower SES → more weight on Medium/High)")
    try:
        cpd = model.get_cpds(("risk_level", 0))
        # This CPT has 3 static parents → 27 conditioning combinations.
        # We just confirm shape and let the user inspect interactively if interested.
        print(f"  Variable: {cpd.variable}")
        print(f"  Variable cardinality: {cpd.variable_card}")
        print(f"  Parents: {[p[0] for p in cpd.variables[1:]]}")
        print(f"  Total table entries: {cpd.values.size} (3 risk levels × 27 parent combos)")
        print(f"  Shape: {cpd.values.shape}")
    except Exception as e:
        print(f"  Could not retrieve: {e}")


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main():
    # Load data
    print(f"Loading data from {DATA_PATH}")
    df_long = pd.read_csv(DATA_PATH, keep_default_na=False, na_values=[""])

    # Reshape
    wide_data = reshape_to_wide(df_long)

    # Build structure
    print("\nBuilding DBN structure...")
    model = build_dbn_structure()

    # Fit
    model = fit_model(model, wide_data)

    # Save
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"\nModel saved to: {MODEL_PATH}")

    # Sanity check
    print_key_cpds(model)

    print("\n" + "=" * 70)
    print("Training complete. Next step: inference — scoring students week by week.")
    print("=" * 70)


if __name__ == "__main__":
    main()