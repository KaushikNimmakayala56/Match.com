# 01_features.py
import pandas as pd
import re
from sentence_transformers import SentenceTransformer

IN = "BEE_DATA.xlsx"
OUT = "profiles_features.parquet"

def clean_text(x:str) -> str:
    x = str(x)
    x = re.sub(r"<[^>]+>", " ", x)
    x = re.sub(r"&[a-z]+;", " ", x)
    x = re.sub(r"[^a-zA-Z0-9 ,.'/-]+", " ", x)
    return re.sub(r"\s+", " ", x).strip().lower()

def friday_bucket(x:str) -> str:
    t = clean_text(x)
    if any(k in t for k in ["bar","club","party","friends","out"]): return "social"
    if any(k in t for k in ["gym","train","practice","workout"]):    return "active"
    if any(k in t for k in ["movie","netflix","home","cook","read","gaming","game"]): return "chill"
    if any(k in t for k in ["travel","trip","drive","hike"]):        return "travel"
    return "unknown"

if __name__ == "__main__":
    df = pd.read_excel(IN).fillna("")
    keep = ["Name","sex","About","skills","favorites","six_things","Friday","message_me_if"]
    df = df[keep].copy()

    # interests pool
    df["interests_text"] = (df["skills"] + " " + df["favorites"] + " " + df["six_things"]).map(clean_text)

    # clean text fields
    df["about_clean"] = df["About"].map(clean_text)
    df["msg_clean"]   = df["message_me_if"].map(clean_text)
    df["friday_bucket"] = df["Friday"].map(friday_bucket)

    # embeddings (AI)
    model = SentenceTransformer("all-MiniLM-L6-v2")
    df["about_emb"] = list(model.encode(df["about_clean"].tolist(), show_progress_bar=True))
    df["msg_emb"]   = list(model.encode(df["msg_clean"].tolist(),   show_progress_bar=True))

    df.to_parquet(OUT, index=False)
    print("Saved", OUT, "rows:", len(df))
