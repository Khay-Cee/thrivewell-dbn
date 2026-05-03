"""
Run inference on the trained Thrivewell DBN to produce weekly risk scores.

APPROACH
--------
pgmpy's DBNInference only supports queries on time slices 0 and 1, which is
too restrictive for our 12-week analysis. Instead, we unroll the DBN by hand
into a flat Bayesian Network with 12 explicit time slices, copy the learned
CPDs into the unrolled network, and run standard Variable Elimination
inference on the result. This gives us exact posteriors at any week.

For each demo student we compute the SMOOTHED posterior:
    P(risk_level @ week_k | all observations from weeks 1..12, static)
which is the most informative score for retrospective clinical review.

Output:
    risk_scores.csv with columns
        student_id, week, p_low, p_medium, p_high, true_risk

Author: Wisdom Nana-Abena Ogbonna
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

from dbn_model import STATIC_VARS, HIDDEN_VAR, OBSERVED_VARS


# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------
DATA_PATH = Path(__file__).parent.parent / "data" / "synthetic_student_wellbeing.csv"
MODEL_PATH = Path(__file__).parent.parent / "data" / "trained_dbn.pkl"
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "risk_scores.csv"

N_WEEKS = 12
N_DEMO_STUDENTS = 5
RISK_STATES = ["High", "Low", "Medium"]   # alphabetical — matches pgmpy's default ordering


# ----------------------------------------------------------------------
# UNROLL THE DBN INTO A FLAT BAYESIAN NETWORK
# ----------------------------------------------------------------------
def unroll_dbn(dbn, n_slices: int) -> DiscreteBayesianNetwork:
    """
    Convert the learned DBN into a flat BN with `n_slices` explicit time slices.

    Naming convention in the unrolled BN:
        f"{var_name}__{slice_idx}"   e.g.  "risk_level__0", "depression__5"

    The DBN has CPDs for slice-0 nodes (initial slice) and slice-1 nodes
    (which represent any later slice given the previous one). We copy them
    into the unrolled BN appropriately.
    """
    bn = DiscreteBayesianNetwork()

    # ── Step 1: add edges in the unrolled network ─────────────────────
    edges = []
    for t in range(n_slices):
        # Within-slice edges (replicated from the slice-0 structure)
        for static in STATIC_VARS:
            edges.append((f"{static}__{t}", f"{HIDDEN_VAR}__{t}"))
        for obs in OBSERVED_VARS:
            edges.append((f"{HIDDEN_VAR}__{t}", f"{obs}__{t}"))

        # Inter-slice edges: previous risk → current risk, and static persistence
        if t > 0:
            edges.append((f"{HIDDEN_VAR}__{t-1}", f"{HIDDEN_VAR}__{t}"))
            for static in STATIC_VARS:
                edges.append((f"{static}__{t-1}", f"{static}__{t}"))

    bn.add_edges_from(edges)

    # ── Step 2: copy CPDs ─────────────────────────────────────────────
    # The DBN stores CPDs keyed by (var_name, slice_id) where slice_id ∈ {0, 1}.
    # CPD at slice 0 is the "initial" CPD; at slice 1, it's the "transition" CPD.
    cpds_dbn = {(c.variable[0], c.variable[1]): c for c in dbn.get_cpds()}

    for t in range(n_slices):
        for var in STATIC_VARS + [HIDDEN_VAR] + OBSERVED_VARS:
            # Pick the right template CPD: slice 0 for t==0, slice 1 for t>0
            template_slice = 0 if t == 0 else 1
            template = cpds_dbn.get((var, template_slice))
            if template is None:
                # Fallback: some pgmpy versions store all CPDs at slice 0
                template = cpds_dbn.get((var, 0))
            if template is None:
                raise RuntimeError(f"No CPD found for variable '{var}'")

            # Build the new CPD with renamed variables: var__t and parents__(t or t-1)
            new_var = f"{var}__{t}"
            new_evidence = []
            new_state_names = {new_var: template.state_names[(var, template.variable[1])]}

            for parent in template.variables[1:]:
                pname, pslice = parent
                # If the parent is in slice 0 of the template, it sits at t (intra-slice)
                # If the parent is in slice 1, it's the *previous* time, so t-1
                if template_slice == 0:
                    new_p = f"{pname}__{t}"
                else:
                    # template_slice == 1: parents at slice 0 are t-1; parents at slice 1 are t (intra-slice)
                    if pslice == 0:
                        new_p = f"{pname}__{t-1}"
                    else:
                        new_p = f"{pname}__{t}"
                new_evidence.append(new_p)
                new_state_names[new_p] = template.state_names[parent]

            new_cpd = TabularCPD(
                variable=new_var,
                variable_card=template.variable_card,
                values=template.get_values(),
                evidence=new_evidence if new_evidence else None,
                evidence_card=template.cardinality[1:].tolist() if new_evidence else None,
                state_names=new_state_names,
            )
            bn.add_cpds(new_cpd)

    bn.check_model()
    return bn


# ----------------------------------------------------------------------
# PICK ILLUSTRATIVE STUDENTS
# ----------------------------------------------------------------------
def pick_demo_students(df: pd.DataFrame, n: int) -> list[int]:
    risk_map = {"Low": 0, "Medium": 1, "High": 2}
    df = df.copy()
    df["risk_idx"] = df["risk_level"].map(risk_map)
    avg_risk = df.groupby("student_id")["risk_idx"].mean().sort_values()
    var_per_student = df.groupby("student_id")["risk_idx"].std().fillna(0)

    picks = []
    picks.append(int(avg_risk.idxmin()))
    picks.append(int(avg_risk.idxmax()))
    middle_pool = var_per_student.drop(picks).sort_values(ascending=False)
    picks.extend(int(s) for s in middle_pool.head(n - 2).index)
    return picks[:n]


# ----------------------------------------------------------------------
# SCORE ONE STUDENT
# ----------------------------------------------------------------------
def score_student(infer: VariableElimination, student_df: pd.DataFrame) -> list[dict]:
    student_id = int(student_df["student_id"].iloc[0])
    print(f"  Scoring student {student_id}...", end=" ", flush=True)

    # Build full evidence: static (from any row) + ALL weekly observations
    evidence = {}
    for var in STATIC_VARS:
        evidence[f"{var}__0"] = student_df[var].iloc[0]
    for k, week_row in student_df.iterrows():
        t = int(week_row["week"]) - 1
        for obs in OBSERVED_VARS:
            evidence[f"{obs}__{t}"] = week_row[obs]

    # Query each week's posterior over risk_level — using SMOOTHED inference
    # (i.e., we condition on observations from ALL weeks, not just past).
    rows = []
    for k, week_row in student_df.iterrows():
        t = int(week_row["week"]) - 1
        result = infer.query(
            variables=[f"{HIDDEN_VAR}__{t}"],
            evidence=evidence,
            show_progress=False,
        )
        state_names = result.state_names[f"{HIDDEN_VAR}__{t}"]
        prob_map = dict(zip(state_names, result.values))
        rows.append({
            "student_id": student_id,
            "week": int(week_row["week"]),
            "p_low":    prob_map.get("Low", np.nan),
            "p_medium": prob_map.get("Medium", np.nan),
            "p_high":   prob_map.get("High", np.nan),
            "true_risk": week_row["risk_level"],
        })

    print("done.")
    return rows


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main():
    print(f"Loading data from {DATA_PATH}")
    # CRITICAL: keep_default_na=False stops pandas from converting "None" to NaN
    df = pd.read_csv(DATA_PATH, keep_default_na=False, na_values=[""])

    print(f"Loading trained DBN from {MODEL_PATH}")
    with open(MODEL_PATH, "rb") as f:
        dbn = pickle.load(f)

    print(f"\nUnrolling DBN to {N_WEEKS}-slice flat Bayesian Network...")
    bn = unroll_dbn(dbn, N_WEEKS)
    print(f"Unrolled BN: {len(bn.nodes())} nodes, {len(bn.edges())} edges")

    print("\nBuilding inference engine (Variable Elimination)...")
    infer = VariableElimination(bn)
    print("Inference engine ready.")

    student_ids = pick_demo_students(df, N_DEMO_STUDENTS)
    print(f"\nRunning inference on {len(student_ids)} students: {student_ids}")
    print("(Smoothed inference — each query conditions on all 12 weeks of evidence)")

    all_rows = []
    for sid in student_ids:
        student_df = df[df["student_id"] == sid].sort_values("week").reset_index(drop=True)
        all_rows.extend(score_student(infer, student_df))

    scores_df = pd.DataFrame(all_rows)
    scores_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nRisk scores saved to: {OUTPUT_PATH}")

    # ── Summary ──
    print("\n" + "=" * 70)
    print("RISK SCORE SUMMARY (smoothed posteriors)")
    print("=" * 70)
    for sid in student_ids:
        sub = scores_df[scores_df["student_id"] == sid]
        sprof = df[df.student_id == sid].iloc[0]
        print(f"\nStudent {sid}:")
        print(f"  Static profile: adversity={sprof.childhood_adversity}, "
              f"parental_mh={sprof.parental_mh_history}, ses={sprof.ses}")
        print(f"  Week  | P(Low)  P(Med)  P(High) | True risk")
        print(f"  ------+-------------------------+-----------")
        for _, row in sub.iterrows():
            print(f"  {int(row['week']):4d}  | "
                  f" {row['p_low']:.3f}   {row['p_medium']:.3f}   {row['p_high']:.3f}  | "
                  f"{row['true_risk']}")


if __name__ == "__main__":
    main()