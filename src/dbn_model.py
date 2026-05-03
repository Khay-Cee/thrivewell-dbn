"""
Dynamic Bayesian Network for Thrivewell student mental-health risk.

Structure:
    Per time slice t:
        risk_level(t) → each weekly observation(t)
        static covariates(t) → risk_level(t)

    Across time slices:
        risk_level(t) → risk_level(t+1)
        static covariates(t) → static covariates(t+1)   (values held constant per student)

We use pgmpy's DynamicBayesianNetwork (DBN) class, which represents the model
as a 2-Time-slice Bayesian Network (2-TBN) and unrolls it for inference.

Author: Wisdom Nana-Abena Ogbonna
"""

from pgmpy.models import DynamicBayesianNetwork as DBN


# ----------------------------------------------------------------------
# VARIABLE GROUPS
# ----------------------------------------------------------------------
# Static covariates: measured once at intake; we treat them as time-invariant
# nodes that influence the hidden risk state in every slice.
STATIC_VARS = [
    "childhood_adversity",
    "parental_mh_history",
    "ses",
]

# The hidden state we want to infer
HIDDEN_VAR = "risk_level"

# Dynamic observed variables (the weekly evidence)
OBSERVED_VARS = [
    "depression",
    "anxiety",
    "wellbeing",
    "sleep_quality",
    "substance_use",
    "academic_stress",
    "social_connectedness",
    "financial_stress",
    "coping_rumination",
]


def build_dbn_structure() -> DBN:
    """
    Build and return the DBN graph structure (no parameters yet).

    pgmpy DBN edges are specified as ((variable_name, slice_index), ...).
    We define edges within slice 0 and edges from slice 0 → slice 1.
    """
    model = DBN()

    # ─────────────────────────────────────────────────────────────────
    # Within-slice edges (slice 0)
    #   - Static covariates → risk_level
    #   - risk_level → each observation
    # ─────────────────────────────────────────────────────────────────
    intra_slice_edges = []

    # Static covariates are parents of the hidden risk state
    for static in STATIC_VARS:
        intra_slice_edges.append(((static, 0), (HIDDEN_VAR, 0)))

    # The hidden risk state is a parent of every observed variable
    for obs in OBSERVED_VARS:
        intra_slice_edges.append(((HIDDEN_VAR, 0), (obs, 0)))

    # ─────────────────────────────────────────────────────────────────
    # Inter-slice edges (slice 0 → slice 1)
    #   - risk_level(t) → risk_level(t+1)        ← the Markov backbone
    #   - static_var(t) → static_var(t+1)        ← static values persist
    # ─────────────────────────────────────────────────────────────────
    inter_slice_edges = [
        ((HIDDEN_VAR, 0), (HIDDEN_VAR, 1)),
    ]
    for static in STATIC_VARS:
        inter_slice_edges.append(((static, 0), (static, 1)))

    # Add all edges to the model in one go
    model.add_edges_from(intra_slice_edges + inter_slice_edges)

    return model


def describe_model(model: DBN) -> None:
    """Pretty-print a summary of the model structure."""
    print("=" * 70)
    print("DYNAMIC BAYESIAN NETWORK STRUCTURE")
    print("=" * 70)

    print("\n── Nodes (slice 0) ──")
    slice_0_nodes = sorted({n for n, t in model.nodes() if t == 0})
    for node in slice_0_nodes:
        print(f"  • {node}")

    print(f"\nTotal nodes per slice: {len(slice_0_nodes)}")

    print("\n── Within-slice edges (slice 0) ──")
    intra = [(u, v) for (u, tu), (v, tv) in model.edges() if tu == tv == 0]
    for u, v in sorted(intra):
        print(f"  {u} → {v}")
    print(f"Total: {len(intra)} edges")

    print("\n── Inter-slice edges (slice 0 → slice 1) ──")
    inter = [(u, v) for (u, tu), (v, tv) in model.edges() if tu == 0 and tv == 1]
    for u, v in sorted(inter):
        print(f"  {u}(t) → {v}(t+1)")
    print(f"Total: {len(inter)} edges")

    print("\n" + "=" * 70)


def main():
    model = build_dbn_structure()
    describe_model(model)
    print("\nModel structure built successfully.")
    print("Next step: learn the conditional probability tables from data.")


if __name__ == "__main__":
    main()