import pandas as pd
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator, BayesianEstimator
from pgmpy.inference import VariableElimination

IN  = "pairs_binned.parquet"
OUT = "pairs_scored.parquet"

if __name__ == "__main__":
    df = pd.read_parquet(IN)

    model = DiscreteBayesianNetwork([
        ("InterestAlign","Compatible"),
        ("AboutAlign","Compatible"),
        ("FridayAlign","Compatible"),
        ("AboutMsg","Compatible"),
    ])

    # Fit CPTs; if MLE errors on small counts, use BayesianEstimator with pseudo_counts
    try:
        model.fit(df, estimator=MaximumLikelihoodEstimator)
    except Exception:
        model.fit(df, estimator=BayesianEstimator, prior_type="BDeu", equivalent_sample_size=1)

    infer = VariableElimination(model)

    scores = []
    for r in df.itertuples(index=False):
        ev = {
            "InterestAlign": r.InterestAlign,
            "AboutAlign": r.AboutAlign,
            "FridayAlign": r.FridayAlign,
            "AboutMsg": r.AboutMsg,
        }
        q = infer.query(variables=["Compatible"], evidence=ev, show_progress=False)
        p1 = float(q.values[1])  # P(Compatible=1)
        scores.append(p1)

    df["bayes_score"] = scores
    df.to_parquet(OUT, index=False)
    print(f"Wrote {OUT}. Example:\n", df.head())
