import pandas as pd
import numpy as np

IN = "pairs_features.parquet"
OUT = "pairs_binned.parquet"

def bin3(x, qs):
    return "low" if x <= qs[0] else ("med" if x <= qs[1] else "high")

if __name__ == "__main__":
    df = pd.read_parquet(IN)

    # quantile cutpoints for sims
    q_inter = df["interest_sim"].quantile([0.33, 0.66]).to_list()
    q_about = df["about_cos"].quantile([0.33, 0.66]).to_list()

    df["InterestAlign"] = df["interest_sim"].apply(lambda x: bin3(x, q_inter))
    df["AboutAlign"]    = df["about_cos"].apply(lambda x: bin3(x, q_about))
    df["FridayAlign"]   = df["friday_align"].map({0: "no", 1: "yes"})
    df["AboutMsg"]      = df["about_msg_hit"].map({0: "no", 1: "yes"})

    # synthetic compatibility probability (transparent, simple)
    base = 0.15
    lift = (
        df["InterestAlign"].map({"low": 0.00, "med": 0.20, "high": 0.45}) +
        df["AboutAlign"].map(   {"low": 0.00, "med": 0.15, "high": 0.25}) +
        df["FridayAlign"].map(  {"no": 0.00, "yes": 0.10}) +
        df["AboutMsg"].map(     {"no": 0.00, "yes": 0.10})
    )
    p = (base + lift).clip(0.02, 0.95)

    rng = np.random.default_rng(7)
    df["Compatible"] = rng.binomial(1, p).astype(int)

    keep = ["u","v","InterestAlign","AboutAlign","FridayAlign","AboutMsg","Compatible"]
    df[keep].to_parquet(OUT, index=False)
    print(f"Saved {OUT} rows: {len(df)}")
    print(df[keep].head())
