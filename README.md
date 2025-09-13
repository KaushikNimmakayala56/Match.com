# 🐝 Bayesian + AI Matcher (Bumble-Inspired Demo)

## 📌 Project Description

This project is a proof-of-concept matchmaking engine that combines AI embeddings and Bayesian reasoning to simulate how dating apps (like Bumble) could rank potential matches more intelligently.

We use a small synthetic dataset (14 One Piece characters with realistic profile attributes) to demonstrate how the pipeline works. The goal is to show that combining semantic understanding of profiles (AI) with probabilistic reasoning (Bayes) produces better, explainable compatibility scores.

## 🔹 Pipeline Overview

### Data Preparation
- Dataset: `BEE_DATA.xlsx` with profile info (Name, sex, About, Skills, Favorites, Six_things, Friday habits, Message_me_if, etc.)
- Preprocessed and cleaned → `profiles_features.parquet`

### AI Feature Extraction
- Text cleaning + normalization
- Interest pool = skills + favorites + six_things
- Semantic embeddings from Sentence-BERT for About and Message_me_if
- Lifestyle bucket derived from Friday

### Pairwise Matching (u, v)
For every male ↔ female pair:
- `interest_sim` → cosine similarity of bag-of-words interests
- `about_cos` → cosine similarity of embeddings
- `about_msg_hit` → overlap of About and Message prompts
- `friday_align` → whether Friday lifestyles match

Output: `pairs_features.parquet`

### Bayesian Model
- Discretize features into Low/Med/High
- Generate synthetic labels (Compatible) to train the Bayesian network
- Fit a Bayesian Network:
  ```
  InterestAlign ─┐
  AboutAlign ────┼──> Compatible
  FridayAlign ───┘
  AboutMsg ──────┘
  ```
- Use inference to compute P(Compatible=1 | evidence) for each pair
- Output: `pairs_scored.parquet`

### Ranking
- For each user, rank all opposite-sex profiles by Bayesian compatibility score
- Export Top-3 matches per user → `TOP_MATCHES.xlsx`

## 🔹 Why This Matters

- **AI adds depth**: instead of keyword matching, embeddings capture nuance (e.g., "surfing" ~ "waves")
- **Bayesian model adds explainability**: compatibility is transparent and probabilistic, not a black-box
- **Demo-ready**: small dataset makes it easy to run, but logic scales to 100K+ profiles

## 📂 Files

- `01_features.py` → preprocess + embeddings
- `02_pairs.py` → build pairwise dataset
- `03_labels.py` → discretize + synthetic labels
- `04_bayes.py` → train Bayesian model + score pairs
- `05_rank.py` → export ranked matches

## ⚡ Installation

```bash
pip install pandas scikit-learn sentence-transformers openpyxl pgmpy
```

## 🚀 Usage

Run the pipeline in sequence:

```bash
python 01_features.py
python 02_pairs.py
python 03_labels.py
python 04_bayes.py
python 05_rank.py
```

## 📊 Output

The final output `TOP_MATCHES.xlsx` contains the top 3 matches for each user based on Bayesian compatibility scores.

---

**End Goal**: A lightweight but powerful demo you can share to show how Bayesian + AI ranking can transform profile matching.
