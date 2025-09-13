# 02_pairs.py
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROFILES = "profiles_features.parquet"
OUT = "pairs_features.parquet"

def main():
    # Load profiles + reset index for safe integer addressing
    pf = pd.read_parquet(PROFILES).fillna("")
    pf = pf.reset_index(drop=True)

    # Build a compact table we’ll use repeatedly
    cols = ["Name","sex","interests_text","about_emb","msg_emb","about_clean","msg_clean","friday_bucket"]
    pf = pf[cols].copy()

    # Vectorize interests (bag-of-words)
    vec = CountVectorizer(min_df=1, max_features=3000)
    X_interests = vec.fit_transform(pf["interests_text"])

    # Split by sex (case-insensitive)
    males   = pf[pf["sex"].str.lower().str.startswith("m")].copy().reset_index(drop=True)
    females = pf[pf["sex"].str.lower().str.startswith("f")].copy().reset_index(drop=True)

    # Map names -> row indices in pf so we can access X_interests rows
    name_to_idx = {pf.loc[i, "Name"]: i for i in range(len(pf))}

    rows = []
    for _, m in males.iterrows():
        for _, f in females.iterrows():
            im = name_to_idx[m["Name"]]
            jf = name_to_idx[f["Name"]]

            # Interest similarity (cosine over BoW)
            inter_sim = float(cosine_similarity(X_interests[im], X_interests[jf])[0,0])

            # About embedding cosine
            a = np.array(m["about_emb"]).reshape(1, -1)
            b = np.array(f["about_emb"]).reshape(1, -1)
            about_cos = float(cosine_similarity(a, b)[0,0])

            # About ↔ Message_me_if keyword hit (very simple overlap)
            about_words_m = set(m["about_clean"].split())
            msg_words_f   = set(f["msg_clean"].split())
            hit_mf = 1 if len(about_words_m & msg_words_f) >= 2 else 0

            about_words_f = set(f["about_clean"].split())
            msg_words_m   = set(m["msg_clean"].split())
            hit_fm = 1 if len(about_words_f & msg_words_m) >= 2 else 0

            about_msg_hit = max(hit_mf, hit_fm)

            # Friday lifestyle alignment (ignore 'unknown')
            friday_align = 1 if (m["friday_bucket"] == f["friday_bucket"] and m["friday_bucket"] != "unknown") else 0

            rows.append({
                "u": m["Name"], "v": f["Name"],
                "interest_sim": inter_sim,
                "about_cos": about_cos,
                "about_msg_hit": int(about_msg_hit),
                "friday_align": int(friday_align),
            })

    pairs = pd.DataFrame(rows)
    pairs.to_parquet(OUT, index=False)
    print(f"Saved {OUT} with {len(pairs)} rows.")
    print(pairs.head())

if __name__ == "__main__":
    main()
