# Detecting Fake Instagram Accounts
 
Final project for **CS6140 Machine Learning**, Northeastern University, Fall 2026.
 
**Team:** Lu-Yin (Rebecca) Wang, Soonbee Hwang, Anqi Zhou
 
**Questions**
1. How well can a classifier that uses only 11 public profile features (such as follower count, post count and profile picture) detect fake or spam Instagram accounts?
2. Do models trained on the Kaggle benchmark still work on real Instagram accounts collected in November 2026?

**What we did.**
1. We trained Logistic Regression, Random Forest and XGBoost on the Kaggle *Instagram Fake Spammer Genuine Accounts* dataset in two setups:
   - **Model A:** the data as published, 50% fake.
   - **Model B:** fakes downsampled to 10%.
2. We tested all six models on two Kaggle test sets (50% and 10% fake).
3. We also tested them on **239 Instagram profiles that we collected and labeled by hand** in November 2026 (14 fake, 5.9%).

**Contents:** [1. Data](#1-data) · [2. Method: training setups and test sets](#2-method-training-setups-and-test-sets) · [3. Results](#3-results) · [4. Repository layout](#4-repository-layout) · [5. Setup](#5-setup) · [6. Dashboard](#6-dashboard) · [7. Privacy](#7-privacy) · [8. Use of AI tools](#8-use-of-ai-tools)
 
## 1. Data
 
**Kaggle.** The dataset is [Instagram Fake Spammer Genuine Accounts](https://www.kaggle.com/datasets/free4ever1/instagram-fake-spammer-genuine-accounts). It has 576 training and 120 test accounts, half of them fake. `data/train.csv` and `data/test.csv` are included, so you don't need to download anything.
 
**Live sample.** These are the public profiles of people who commented on the 20 posts listed in `data/seed_posts.txt`. The posts mix ordinary posts with giveaway and promo posts that attract spam; they were not chosen based on how fake the commenters look. Collection had two steps:
1. Apify's Instagram Comment Scraper returned the commenters' usernames.
2. Apify's Instagram Profile Scraper returned each commenter's public profile.
Each profile was turned into the same 11 features as Kaggle. One team member then labeled every profile as fake or genuine by hand, following [`LABELING_RUBRIC.md`](LABELING_RUBRIC.md).
 
The raw profiles and labels (`data/live_*`) are personal data, so they are git-ignored and **not in this repository**. Only aggregate results (`results/live_*`) are published.
 
**The 11 features**
 
| Group | Features |
|---|---|
| Profile | `profile pic` (1 = has a non-default picture), `private`, `external URL`, `description length` (characters in the bio) |
| Name | `nums/length username` and `nums/length fullname` (share of digits), `fullname words`, `name==username` |
| Activity | `#posts`, `#followers`, `#follows` |
 
The models never see posts, photos or comments.
 
## 2. Method: training setups and test sets
 
We trained three algorithms (Logistic Regression, Random Forest, XGBoost), each tuned with stratified 5-fold cross-validation, in two training setups. That gives six models.
 
**Training setups**
 
| | Model A (50% fake) | Model B (10% fake) |
|---|---|---|
| Training data | Kaggle `train.csv`, 2 exact duplicate rows dropped | Same genuine accounts, fakes randomly downsampled |
| Training accounts | 574: 287 genuine + 287 fake | 319: 287 genuine + 32 fake |
| Class weighting | None | Fakes weighted about 9× (`class_weight="balanced"` / `scale_pos_weight`) |
| Tuned threshold (LogReg / RF / XGB) | 0.43 / 0.41 / 0.62 | 0.68 / 0.54 / 0.85 |
 
**Test sets**
 
| Test set | Accounts (genuine + fake) | Share of fakes | Notes |
|---|---|---|---|
| Kaggle 50/50 | 120 (60 + 60) | 50% | Kaggle `test.csv` as published |
| Kaggle 90/10 | 67 (60 + 7) | 10% | Fakes downsampled; repeated over 10 random seeds, mean ± std reported |
| Live Instagram | 239 (225 + 14) | 5.9% | Commenters on 20 public posts, collected 14 Nov 2026, labeled by hand |
 
Every model is scored on every test set, at the default threshold of 0.5 and at its tuned threshold.
 
## 3. Results
 
Kaggle 90/10 test vs live Instagram, the two settings where fakes are rare (10% and 5.9%):
 
| | Kaggle test, 90/10 | Live Instagram sample (5.9% fake) |
|---|---|---|
| Best F1 | 0.84: XGBoost, Model A, tuned threshold | 0.42: Logistic Regression, Model B, tuned threshold (0.68) |
| PR-AUC, all 6 models | 0.87–0.95 | 0.56–0.77 |
| Recall at threshold 0.5 | 0.70–0.97 | 1.00 for 5 of 6 models |
| Share of genuine accounts flagged at 0.5 | 2–12% | 15–42% |
 
- **The fakes transfer; the genuine accounts don't.** Live fakes look like Kaggle fakes (no posts, no bio, no profile picture), so recall stays high. Today's real users are much less active than Kaggle's genuine accounts (median 229 vs 655 followers; 14% vs 1.4% with no posts), so many of them look fake to the models.
- **The false positives are real people who rarely post.** The genuine accounts that XGBoost (Model A) flags have a median of 3 posts and 43 followers.
- **Training at a realistic ratio helps but does not fix it.** Model B flags fewer real users than Model A (XGBoost: 44 vs 85 of 225), but even the best setup flags about 2.8 genuine accounts per fake caught.
All tables, with 95% bootstrap confidence intervals, are in [`results/RESULTS.md`](results/RESULTS.md).
 
## 4. Repository layout
 
```
ml_fake_detection/
├── notebooks/
│   ├── 01_train_models.ipynb        train the 6 models, test on Kaggle
│   ├── 02_collect_live_data.ipynb   collect live Instagram profiles
│   └── 03_evaluate_live.ipynb       test the 6 models on live data
├── data/
│   ├── train.csv, test.csv          Kaggle dataset
│   └── seed_posts.txt               the 20 posts used for the live sample
├── models/                          6 trained models + their settings
├── results/                         result tables, figures, RESULTS.md
├── docs/                            README screenshots
├── .streamlit/config.toml           dashboard theme
├── EDA.ipynb                        first look at the Kaggle data
├── app.py                           Streamlit dashboard
├── LABELING_RUBRIC.md               how live profiles were labeled
└── requirements.txt                 Python packages
```
 
## 5. Setup
 
Requires Python 3.10 or later (developed with 3.12).
 
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
 
## 6. Dashboard
 
```bash
streamlit run app.py
```
 
The trained models are already in `models/`, so no training is needed. The app has four tabs:
 
| Tab | What it shows |
|---|---|
| **Project overview** | The question, both training setups, all three test sets, the Kaggle and live results tables, the findings, and the weights each model learned |
| **Score an account** | Type in a profile or load one of 5 made-up examples. A preview card shows the profile and its warning signs. Models A and B each give a probability of fake, a verdict, and a chart of which features pushed the score. |
| **Threshold trade-off** | Precision and recall as the threshold moves, on the Kaggle test set resampled to 50%, 25%, 10% or 5% fakes |
| **Live Instagram results** | For the model chosen in the sidebar: fakes caught out of 14, genuine accounts flagged out of 225, precision, and the live vs Kaggle precision-recall curves |
 
In the sidebar you can choose the algorithm, set the decision threshold, or switch to each model's tuned threshold. The app never contacts Instagram: it only scores what you type in.
 
### Screenshots
 
<table>
<tr>
<td width="50%" valign="top"><b>Project overview</b><br>Setups, test sets, results tables and findings on one page.<br><br><img src="docs/app_overview.png" width="420" alt="Project overview tab"></td>
<td width="50%" valign="top"><b>Score an account</b><br>A real user who rarely posts is scored as fake by both Model A (0.94) and Model B (0.99).<br><br><img src="docs/app_score.png" width="420" alt="Score an account tab"></td>
</tr>
<tr>
<td width="50%" valign="top"><b>Threshold trade-off</b><br>Precision and recall of Models A and B as the threshold moves, with 10% fakes.<br><br><img src="docs/app_threshold.png" width="420" alt="Threshold trade-off tab"></td>
<td width="50%" valign="top"><b>Live Instagram results</b><br>XGBoost catches all 14 live fakes; Model A also flags 85 of 225 real accounts, Model B 44.<br><br><img src="docs/app_live.png" width="420" alt="Live Instagram results tab"></td>
</tr>
</table>
Click an image to see it full size.
 
## 7. Privacy
 
We collected only public profile metadata. Usernames are never printed in the notebooks, and raw profiles and labels stay out of git.
 
## 8. Use of AI tools
 
We used AI assistants (Claude) to help with code, debugging, explanations and editing. All modeling decisions, labels and reported results are our own. The prompts are listed in the final report.
 