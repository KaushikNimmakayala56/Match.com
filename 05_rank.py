import pandas as pd

IN = "pairs_scored.parquet"
OUT = "TOP_MATCHES.xlsx"

if __name__ == "__main__":
    df = pd.read_parquet(IN)
    tops = []
    for u, grp in df.groupby("u"):
        g = grp.sort_values("bayes_score", ascending=False).head(3)
        for r in g.itertuples(index=False):
            tops.append([u, r.v, round(r.bayes_score, 3),
                         r.InterestAlign, r.AboutAlign, r.FridayAlign, r.AboutMsg])

    out = pd.DataFrame(tops, columns=["user","match","bayes_score",
                                      "InterestAlign","AboutAlign","FridayAlign","AboutMsg"])
    out.to_excel(OUT, index=False)
    print(f"Wrote {OUT} with {len(out)} rows")
