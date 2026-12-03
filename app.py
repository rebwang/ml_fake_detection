"""Streamlit risk dashboard: compares the balanced- and imbalanced-trained models.

  streamlit run app.py
"""
import json
import re
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_score, recall_score

# The 11 features, named as in the Kaggle "Instagram Fake Spammer Genuine Accounts" files
# (same definitions as notebooks/01_train_models.ipynb and 02_collect_live_data.ipynb).
FEATURES = [
    "profile pic", "nums/length username", "fullname words", "nums/length fullname",
    "name==username", "description length", "external URL", "private",
    "#posts", "#followers", "#follows",
]
LABEL = "fake"
COUNT_FEATURES = ["description length", "#posts", "#followers", "#follows"]
OTHER = [f for f in FEATURES if f not in COUNT_FEATURES]  # column order after preprocessing


def _digit_ratio(s: str) -> float:
    s = s or ""
    return round(sum(c.isdigit() for c in s) / len(s), 2) if s else 0.0


def profile_to_features(username, full_name, biography, external_url,
                        is_private, posts, followers, follows, has_profile_pic) -> dict:
    """Turn raw public profile metadata into the 11 dataset features."""
    full_name = (full_name or "").strip()
    norm = lambda s: re.sub(r"[^a-z0-9]", "", (s or "").lower())
    return {
        "profile pic": int(bool(has_profile_pic)),
        "nums/length username": _digit_ratio(username),
        "fullname words": len(full_name.split()),
        "nums/length fullname": _digit_ratio(full_name),
        "name==username": int(bool(full_name) and norm(full_name) == norm(username)),
        "description length": len(biography or ""),
        "external URL": int(bool(external_url)),
        "private": int(bool(is_private)),
        "#posts": int(posts or 0),
        "#followers": int(followers or 0),
        "#follows": int(follows or 0),
    }


def evaluate(y_true, prob, threshold=0.5) -> dict:
    """Precision / recall / confusion counts for the fake class at a threshold."""
    y_true = np.asarray(y_true)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}

ROOT = Path(__file__).resolve().parent  # works no matter where `streamlit run` is started
MODELS, DATA, RESULTS = ROOT / "models", ROOT / "data", ROOT / "results"
NAMES = {"logreg": "Logistic Regression", "rf": "Random Forest", "xgb": "XGBoost"}
CFG_LABEL = {"balanced": "50/50", "imbalanced": "90/10"}
# Longer descriptions of the two training setups, shown above each score.
CFG_TITLE = {"balanced": "Model A: trained on 50% fake accounts",
             "imbalanced": "Model B: trained on 10% fake accounts"}
CFG_DESC = {
    "balanced": "Kaggle training data as published: 574 accounts, half of them fake (287 + 287). "
                "Fakes are far more common here than on a real platform.",
    "imbalanced": "Same Kaggle genuine accounts (287) plus only 32 fakes, so about 1 in 10 is fake. "
                  "Closer to a real platform, where most accounts are genuine.",
}

# Example accounts for demos. All are made up; none is a real profile.
# Fields: username, full name, bio, external URL, private, posts, followers, following, has picture
PRESETS = {
    "Active genuine user": ("emma.rose.studio", "Emma Rose",
                            "Coffee, film photos & weekend hikes. Boston", "linktr.ee/emma",
                            False, 248, 812, 430, True),
    "Casual user (default)": ("john_smith1998", "John Smith", "", "", False, 12, 150, 300, True),
    "Real user who rarely posts (lurker)": ("minjun_k0921", "Minjun Kim", "", "", False, 3, 45, 290, True),
    "Promo / spam account": ("crypto.gains.4u", "Crypto Gains", "DM for promo. Giveaways daily", "",
                             False, 2, 15, 2400, True),
    "Empty bot account": ("jessica84729361", "", "", "", False, 0, 1, 610, False),
}
FIELDS = ["username", "full_name", "bio", "url", "private", "posts", "followers", "follows", "has_pic"]

st.set_page_config(page_title="Instagram fake account check", page_icon="🔍", layout="wide")

# ---------- look and feel ----------
import html as _html

IG_GRADIENT = "linear-gradient(45deg, #f9ce34 0%, #ee2a7b 45%, #6228d7 100%)"

CSS = """
<style>
.block-container {padding-top: 3.2rem; max-width: 1250px;}
.hero {position: relative; overflow: hidden; border-radius: 22px; padding: 30px 34px 26px 34px;
       background: linear-gradient(rgba(255,255,255,.38), rgba(255,255,255,.38)), GRAD; color: #111;
       margin-bottom: 14px; box-shadow: 0 10px 30px rgba(98,40,215,.18);}
.hero h1 {color: #111 !important; font-size: 2.1rem; line-height: 1.15; margin: 0 0 8px 0; padding: 0;
          max-width: min(760px, calc(100% - 190px));}
.hero p {color: #222; font-size: 1.02rem; margin: 0; max-width: min(720px, calc(100% - 190px));}
.hero .tag {display: inline-block; color: #111; background: rgba(255,255,255,.55); border: 1px solid rgba(0,0,0,.12);
            border-radius: 999px; padding: 3px 12px; font-size: .78rem; letter-spacing: .08em;
            text-transform: uppercase; margin-bottom: 12px; font-weight: 600;}
.hero .deco {position: absolute; opacity: .18;}
.hero .lens {position: absolute; right: 34px; top: 50%; transform: translateY(-50%); width: 150px; height: 150px;}
@media (max-width: 900px) {.hero .lens {display: none;} .hero h1, .hero p {max-width: 100%;}}

[role="tablist"] {gap: 8px !important; border-bottom: none !important; margin-bottom: 8px;}
[role="tablist"] [role="tab"] {background: #fff; border: 1px solid #dbdbdb !important; border-radius: 999px;
       padding: 8px 18px !important; height: auto; margin: 0 !important; cursor: pointer;}
[role="tablist"] [role="tab"] p {font-weight: 600; color: #262626;}
[role="tablist"] [role="tab"][aria-selected="true"] {background: GRAD; border-color: transparent !important;}
[role="tablist"] [role="tab"][aria-selected="true"] p {color: #fff !important;}
.react-aria-SelectionIndicator, [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {display: none !important;}

.howto {background: #fff; border: 1px solid #dbdbdb; border-left: 4px solid #d62976; border-radius: 10px;
         padding: 10px 14px; font-size: .9rem; color: #333; margin: 4px 0 12px 0;}
.card {background: #fff; border: 1px solid #dbdbdb; border-radius: 16px; padding: 18px 20px;}
.section-label {font-size: .78rem; letter-spacing: .1em; text-transform: uppercase; color: #8e8e8e;
                font-weight: 600; margin: 4px 0 8px 2px;}

.ig {display: flex; gap: 22px; align-items: center;}
.ig .ring {flex: 0 0 auto; width: 96px; height: 96px; border-radius: 50%; padding: 3px; background: GRAD;}
.ig .ring.none {background: #dbdbdb;}
.ig .avatar {width: 100%; height: 100%; border-radius: 50%; border: 3px solid #fff; background: #efefef;
             display: flex; align-items: center; justify-content: center; overflow: hidden;}
.ig .avatar span {font-size: 2rem; font-weight: 700; color: #fff;}
.ig .user {font-size: 1.2rem; font-weight: 600; color: #262626; word-break: break-all;}
.ig .stats {display: flex; gap: 22px; margin: 8px 0 6px 0; font-size: .95rem; color: #262626;}
.ig .stats b {font-weight: 700;}
.ig-name {font-weight: 600; font-size: .93rem; margin-top: 10px; color: #262626;}
.ig-bio {font-size: .93rem; color: #262626; white-space: pre-wrap; margin-top: 2px;}
.ig-bio.empty {color: #b3b3b3; font-style: italic;}
.ig-link {font-size: .9rem; color: #00376b; font-weight: 600; margin-top: 2px;}
.badge {display: inline-block; font-size: .72rem; border-radius: 6px; padding: 1px 7px; margin-left: 6px;
        background: #efefef; color: #555; vertical-align: middle;}
.grid {display: grid; grid-template-columns: repeat(3, 1fr); gap: 3px; margin-top: 14px;}
.grid div {height: 58px; border-radius: 4px;}
.clues {margin-top: 14px; display: flex; flex-wrap: wrap; gap: 6px;}
.clue {font-size: .8rem; border-radius: 999px; padding: 3px 10px; border: 1px solid;}
.clue.red {color: #c4183c; border-color: #f3b8c4; background: #fff1f4;}
.clue.ok {color: #0b6e4f; border-color: #b6e3d2; background: #effaf5;}

.verdict {position: relative; background: #fff; border: 1px solid #dbdbdb; border-radius: 16px;
          padding: 18px 20px 16px 20px; overflow: hidden;}
.verdict h4 {margin: 0 0 4px 0; font-size: 1.05rem;}
.verdict .desc {font-size: .82rem; color: #737373; margin-bottom: 12px; max-width: 78%;}
.verdict .prob {font-size: 2.6rem; font-weight: 800; line-height: 1;}
.verdict .plabel {font-size: .8rem; color: #8e8e8e; margin-top: 2px;}
.meter {position: relative; height: 10px; border-radius: 999px; margin: 14px 0 6px 0;
        background: #dbdbdb;}
.meter .tick {position: absolute; top: -5px; width: 2px; height: 20px; background: #262626;}
.meter .dot {position: absolute; top: -5px; width: 20px; height: 20px; margin-left: -10px; border-radius: 50%;
             background: #fff; border: 3px solid #262626; box-shadow: 0 1px 4px rgba(0,0,0,.25);}
.meter-legend {display: flex; justify-content: space-between; font-size: .72rem; color: #8e8e8e;}
.stamp {position: absolute; right: 16px; top: 18px; transform: rotate(-9deg); border: 3px solid;
        border-radius: 8px; padding: 4px 10px; font-weight: 800; letter-spacing: .08em; font-size: .9rem;
        text-transform: uppercase; background: rgba(255,255,255,.85);}
.stamp.fake {color: #ed4956; border-color: #ed4956;}
.stamp.real {color: #2bb673; border-color: #2bb673;}
</style>
""".replace("GRAD", IG_GRADIENT)

# Small line icons drawn for this app (not Instagram's artwork).
ICON = {
    "heart": '<svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2"><path d="M12 21s-7-4.4-9.5-9A5.5 5.5 0 0 1 12 6a5.5 5.5 0 0 1 9.5 6C19 16.6 12 21 12 21z"/></svg>',
    "bubble": '<svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/></svg>',
    "at": '<svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2"><circle cx="12" cy="12" r="4"/><path d="M16 8v5a3 3 0 0 0 6 0v-1a10 10 0 1 0-4 8"/></svg>',
    "user": '<svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2"><circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/></svg>',
    "hash": '<svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2"><path d="M4 9h16M4 15h16M10 3 8 21M16 3l-2 18"/></svg>',
}
LENS = ('<svg class="lens" viewBox="0 0 120 120" fill="none">'
        '<circle cx="50" cy="50" r="36" stroke="#fff" stroke-width="8" fill="rgba(255,255,255,.12)"/>'
        '<line x1="77" y1="77" x2="108" y2="108" stroke="#fff" stroke-width="12" stroke-linecap="round"/>'
        '<circle cx="50" cy="42" r="11" fill="#fff" opacity=".9"/>'
        '<path d="M30 70a20 16 0 0 1 40 0" fill="#fff" opacity=".9"/>'
        '<text x="64" y="40" font-size="22" font-weight="800" fill="#fff" font-family="sans-serif">?</text></svg>')
SILHOUETTE = ('<svg viewBox="0 0 24 24" width="70%" fill="#c7c7c7"><circle cx="12" cy="9" r="4.5"/>'
              '<path d="M3 22a9 8 0 0 1 18 0z"/></svg>')
GRID_COLORS = ["#fde0e8", "#e8defa", "#fff0cc", "#dff1fb", "#fbe3d4", "#e2f4e8"]


def hero():
    deco = "".join(
        f'<div class="deco" style="left:{x}%;top:{y}%;width:{s}px;height:{s}px;transform:rotate({r}deg)">{ICON[k]}</div>'
        for k, x, y, s, r in [("heart", 66, 10, 34, -12), ("bubble", 70, 66, 30, 10), ("at", 79, 80, 24, 0),
                              ("hash", 74, 34, 24, 8), ("heart", 91, 80, 22, 14), ("at", 94, 8, 20, 0)])
    return (f'<div class="hero">{deco}{LENS}<div class="tag">Fake account investigation</div>'
            '<h1>How likely is this Instagram account to be fake or spam?</h1>'
            '<p>Enter a public profile or load an example. Two models estimate the probability (0 to 1) that the '
            'account is fake or spam, using only 11 public profile features.</p></div>')


def fmt_count(n):
    n = int(n)
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.1f}K" if n >= 1e4 else f"{n:,}"


def clues(f):
    """Plain-language reading of the features, the same signals the models use."""
    red, ok = [], []
    (ok if f["profile pic"] else red).append("profile picture" if f["profile pic"] else "no profile picture")
    if f["nums/length username"] >= 0.2:
        red.append(f"{f['nums/length username']:.0%} of username is digits")
    else:
        ok.append("few digits in username")
    (red if f["description length"] == 0 else ok).append("empty bio" if f["description length"] == 0 else "has a bio")
    if f["#posts"] == 0:
        red.append("no posts")
    elif f["#posts"] >= 20:
        ok.append(f"{int(f['#posts'])} posts")
    if f["#follows"] > 5 * max(f["#followers"], 1) and f["#follows"] > 100:
        red.append("follows far more than follow back")
    if f["#followers"] < 20:
        red.append("very few followers")
    if f["fullname words"] == 0:
        red.append("no full name")
    if f["external URL"]:
        ok.append("external link")
    return ("".join(f'<span class="clue red">{_html.escape(c)}</span>' for c in red)
            + "".join(f'<span class="clue ok">{_html.escape(c)}</span>' for c in ok))


def profile_card(username, full_name, bio, url, private, posts, followers, follows, has_pic, feats):
    u = _html.escape(username or "username")
    initial = _html.escape((full_name or username or "?").strip()[:1].upper() or "?")
    avatar = (f'<div class="ring"><div class="avatar" style="background:{IG_GRADIENT}"><span>{initial}</span></div></div>'
              if has_pic else f'<div class="ring none"><div class="avatar">{SILHOUETTE}</div></div>')
    lock = '<span class="badge">&#128274; private</span>' if private else ""
    bio_html = (f'<div class="ig-bio">{_html.escape(bio)}</div>' if bio
                else '<div class="ig-bio empty">No bio</div>')
    link = f'<div class="ig-link">&#128279; {_html.escape(url)}</div>' if url else ""
    n_tiles = 0 if private else min(int(posts), 6)
    grid = ("".join(f'<div style="background:{GRID_COLORS[i]}"></div>' for i in range(n_tiles))
            + "".join('<div style="background:#f4f4f4;border:1px dashed #e0e0e0"></div>' for _ in range(6 - n_tiles)))
    return (f'<div class="card"><div class="ig">{avatar}<div><div class="user">{u}{lock}</div>'
            f'<div class="stats"><span><b>{fmt_count(posts)}</b> post{"" if int(posts) == 1 else "s"}</span>'
            f'<span><b>{fmt_count(followers)}</b> follower{"" if int(followers) == 1 else "s"}</span>'
            f'<span><b>{fmt_count(follows)}</b> following</span></div>'
            f'</div></div><div class="ig-name">{_html.escape(full_name)}</div>{bio_html}{link}'
            f'<div class="grid">{grid}</div><div class="clues">{clues(feats)}</div></div>')


def verdict_card(title, desc, p, t, tuned_t):
    fake = p >= t
    stamp = '<div class="stamp fake">Likely fake</div>' if fake else '<div class="stamp real">Looks genuine</div>'
    color = "#ed4956" if fake else "#2bb673"
    return (f'<div class="verdict">{stamp}<h4>{_html.escape(title)}</h4><div class="desc">{_html.escape(desc)}</div>'
            f'<div class="prob" style="color:{color}">{p:.2f}</div>'
            f'<div class="plabel">probability that the account is fake &middot; flagged at &ge; {t:.2f}'
            f' (tuned: {tuned_t:.2f})</div>'
            f'<div class="meter"><div class="tick" style="left:{t * 100:.1f}%"></div>'
            f'<div class="dot" style="left:{p * 100:.1f}%"></div></div>'
            '<div class="meter-legend"><span>genuine</span><span>| threshold</span><span>fake</span></div></div>')

st.markdown(CSS, unsafe_allow_html=True)


def apply_preset():
    for k, v in zip(FIELDS, PRESETS[st.session_state.preset]):
        st.session_state[k] = v


if "username" not in st.session_state:  # first run: fill the inputs from the default preset
    st.session_state.preset = "Casual user (default)"
    apply_preset()


@st.cache_resource
def load_models():
    out = {}
    for p in sorted(MODELS.glob("*.joblib")):
        meta = json.loads(p.with_name(p.stem + ".meta.json").read_text())
        out[(meta["config"], meta["model"])] = (joblib.load(p), meta)
    return out


def contributions(model, name, x: pd.DataFrame) -> pd.Series:
    """Per-feature contribution to this prediction (log-odds scale where available)."""
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    z = prep.transform(x)
    cols = COUNT_FEATURES + OTHER  # column order produced by the preprocessing step
    if name == "logreg":
        vals = clf.coef_[0] * z[0]
    elif name == "xgb":
        import xgboost as xgb
        vals = clf.get_booster().predict(xgb.DMatrix(z), pred_contribs=True)[0][:-1]
    else:  # random forest: global importances only
        vals = clf.feature_importances_
    return pd.Series(vals, index=cols).sort_values(key=np.abs, ascending=False)


models = load_models()
if not models:
    st.error("No saved models found. Run `notebooks/01_train_models.ipynb` first.")
    st.stop()

st.markdown(hero(), unsafe_allow_html=True)
with st.expander("What counts as \"fake\", and what does the model look at?"):
    st.markdown(
        "**Fake** means a fake or spam account, as labeled in the Kaggle *Instagram Fake Spammer Genuine Accounts* "
        "dataset: bots, bought followers, and accounts made to spam or promote. **Genuine** means a real person, "
        "business or creator.\n\n"
        "The models see only these 11 profile features, not posts, photos or comments:\n"
        "- **Profile:** has a profile picture, is private, has an external link, bio length\n"
        "- **Name:** share of digits in the username and in the full name, number of words in the full name, "
        "whether the full name equals the username\n"
        "- **Activity:** number of posts, followers and accounts followed\n\n"
        "In the training data, fakes typically have no profile picture, no bio, no posts, few followers and "
        "usernames with many digits. A real user who rarely posts can look the same, so a high score means "
        "\"worth a human review\", not proof that the account is fake."
    )

model_name = st.sidebar.selectbox("Model", list(NAMES), format_func=NAMES.get, index=2)
use_tuned = st.sidebar.toggle("Use each model's tuned threshold", False,
                              help="Tuned = the threshold that maximised F1 on out-of-fold training predictions.")
threshold = st.sidebar.slider("Decision threshold", 0.05, 0.95, 0.5, 0.05, disabled=use_tuned)

tab_about, tab_score, tab_perf, tab_live = st.tabs(
    ["Project overview", "Score an account", "Threshold trade-off", "Live Instagram results"])

def r2(df):
    """Round numeric columns half-up to 2 decimals, the same way as the report."""
    num = df.select_dtypes("float").columns
    df[num] = np.floor(df[num] * 100 + 0.5 + 1e-9) / 100
    return df


MODEL_NAME = {"logreg": "Logistic Regression", "rf": "Random Forest", "xgb": "XGBoost"}
TRAIN_NAME = {"balanced": "A (50% fake)", "imbalanced": "B (10% fake)"}

def howto(text):
    st.markdown(f'<div class="howto"><b>How to read this.</b> {text}</div>', unsafe_allow_html=True)


@st.cache_data
def learned_weights():
    """Logistic Regression coefficients and tree-model feature importances for both setups."""
    names = COUNT_FEATURES + OTHER
    out = {}
    for m in ["logreg", "rf", "xgb"]:
        cols = {}
        for cfg in ["balanced", "imbalanced"]:
            if (cfg, m) in models:
                clf = models[(cfg, m)][0].named_steps["clf"]
                vals = clf.coef_[0] if m == "logreg" else clf.feature_importances_
                cols[TRAIN_NAME[cfg]] = pd.Series(vals, index=names)
        out[m] = pd.DataFrame(cols)
    return out


with tab_about:
    st.markdown("**Goal.** Test whether a fake-account classifier trained on a public benchmark still works on "
                "real Instagram accounts today. Each model sees only 11 public profile features (no posts or photos) "
                "and outputs the probability that an account is fake or spam.")

    st.subheader("1. Two training setups")
    thr = {cfg: " / ".join(f"{models[(cfg, m)][1]['tuned_threshold']:.2f}" for m in ["logreg", "rf", "xgb"]
                           if (cfg, m) in models) for cfg in ["balanced", "imbalanced"]}
    st.table(pd.DataFrame({
        "Model A (50% fake)": ["Kaggle train.csv as published", "574: 287 genuine + 287 fake",
                               "Not needed (classes are equal)", thr["balanced"]],
        "Model B (10% fake)": ["Kaggle train.csv, fakes randomly downsampled", "319: 287 genuine + 32 fake",
                               "Each fake counts about 9 times as much as a genuine account", thr["imbalanced"]],
    }, index=["Training data", "Accounts", "Class weighting", "Tuned threshold (LogReg / RF / XGB)"]))
    st.caption("Each setup trains three algorithms (Logistic Regression, Random Forest, XGBoost), tuned by 5-fold "
               "cross-validation. Tuned threshold = the cutoff that maximised F1 on the training data.")

    st.subheader("2. Three test sets")
    st.table(pd.DataFrame({
        "Kaggle 50/50": ["Kaggle test.csv", "120 (60 genuine + 60 fake)", "50%"],
        "Kaggle 90/10": ["Kaggle test.csv, fakes downsampled", "67 (60 + 7), 10 random draws", "10%"],
        "Live Instagram": ["Commenters on 20 public posts, Nov 2026", "239 (225 + 14), labeled by hand", "5.9%"],
    }, index=["Source", "Accounts", "Share of fakes"]))

    if (RESULTS / "summary.csv").exists():
        st.subheader("3. Results on Kaggle (tuned threshold)")
        howto("<b>Precision</b> = of the accounts flagged, the share that are really fake. "
              "<b>Recall</b> = of the real fakes, the share that were caught. <b>F1</b> combines the two (1 = perfect). "
              "<b>PR-AUC</b> scores how well the model ranks fakes above genuine accounts across all thresholds; "
              "a random guess scores the share of fakes (0.50 or 0.10 here).")
        s_ = pd.read_csv(RESULTS / "summary.csv")
        s_ = s_[s_.threshold_type == "tuned"]
        rows = []
        for (m, cfg), g in s_.groupby(["model", "trained_on"], sort=False):
            b = g[g.test_set == "balanced_test"].iloc[0]
            i = g[g.test_set == "imbalanced_test"].iloc[0]
            rows.append({"Algorithm": MODEL_NAME[m], "Model": TRAIN_NAME[cfg],
                         "F1, 50/50 test": b.f1_mean, "F1, 90/10 test": i.f1_mean,
                         "Precision, 90/10": i.precision_mean, "Recall, 90/10": i.recall_mean,
                         "PR-AUC, 90/10": i.pr_auc_mean})
        st.dataframe(r2(pd.DataFrame(rows)).style.format(precision=2), hide_index=True)
        st.caption("90/10 values are averages over 10 random test sets.")

    if (RESULTS / "live_results.csv").exists():
        st.subheader("4. Results on live Instagram (threshold 0.5)")
        howto("Each row is one saved model scoring the same 239 real accounts. Read the two count columns first: "
              "a good model catches all 14 fakes <i>and</i> flags few of the 225 genuine accounts. "
              "Random-guess PR-AUC here is 0.06.")
        l_ = pd.read_csv(RESULTS / "live_results.csv")
        l_ = l_[l_.threshold_type == "default_0.5"]
        st.dataframe(pd.DataFrame({
            "Algorithm": l_.model.map(MODEL_NAME), "Model": l_.trained_on.map(TRAIN_NAME),
            "Fakes caught (of 14)": l_.tp.astype(int), "Genuine wrongly flagged (of 225)": l_.fp.astype(int),
            "Precision": l_.precision, "Recall": l_.recall, "F1": l_.f1, "PR-AUC": l_.pr_auc,
        }).pipe(r2).style.format(precision=2, subset=["Precision", "Recall", "F1", "PR-AUC"]), hide_index=True)
        st.caption("Best overall: Logistic Regression, Model B, at its tuned threshold 0.68: all 14 fakes caught, "
                   "39 genuine flagged, F1 0.42.")

    st.subheader("5. Findings")
    st.markdown(
        "- **Kaggle looks almost solved.** F1 up to 0.94 (50/50 test) and 0.84 (90/10 test), both from XGBoost, Model A.\n"
        "- **Live Instagram is much harder.** Five of six models still catch all 14 fakes, but precision is at most "
        "0.29: at least 2.8 real accounts are flagged for every fake caught.\n"
        "- **The cause is the genuine accounts.** Live fakes look like Kaggle fakes, but today's real users are much "
        "less active than Kaggle's (median 229 vs 655 followers; 14% vs 1.4% with no posts), so quiet real users "
        "look fake to the models.\n"
        "- **Training at a realistic ratio helps but does not fix it.** Model B flags fewer real users than Model A "
        "(e.g. XGBoost: 44 vs 85 of 225).\n\n"
        "Try it: in **Score an account**, load *Real user who rarely posts*. Both models call it fake."
    )

    with st.expander("What each model learned (weights)"):
        w = learned_weights()
        st.markdown("**Logistic Regression coefficients.** Positive = pushes towards fake, negative = towards "
                    "genuine. Size = effect of a one-standard-deviation change in that feature "
                    "(counts are log-transformed first).")
        st.table(w["logreg"].sort_values(TRAIN_NAME["balanced"], key=np.abs, ascending=False)
                 .style.format(precision=2))
        st.markdown("**Random Forest and XGBoost feature importance.** Share of the model's decisions that rely on "
                    "each feature (each column sums to 1). Importance has no direction.")
        imp = pd.concat({"Random Forest": w["rf"], "XGBoost": w["xgb"]}, axis=1)
        st.table(imp.sort_values(("XGBoost", TRAIN_NAME["balanced"]), ascending=False).style.format(precision=2))
        st.caption("Model B's Logistic Regression is more strongly regularised (C = 0.1 vs 10), so its coefficients "
                   "are smaller. Both setups rely most on followers, profile picture, posts and digits in the username.")

with tab_score:
    mode = st.radio("Input", ["Profile details", "Raw feature values"], horizontal=True)
    if mode == "Profile details":
        left, right = st.columns([1.15, 1], gap="large")
        with left:
            st.markdown('<div class="section-label">Profile details</div>', unsafe_allow_html=True)
            st.selectbox("Load an example account", list(PRESETS), key="preset", on_change=apply_preset)
            c1, c2 = st.columns(2)
            username = c1.text_input("Username", key="username")
            full_name = c1.text_input("Full name", key="full_name")
            bio = c1.text_area("Bio", key="bio", height=90)
            url = c1.text_input("External URL", key="url")
            has_pic = c2.checkbox("Has a profile picture", key="has_pic")
            private = c2.checkbox("Private account", key="private")
            posts = c2.number_input("Posts", 0, key="posts")
            followers = c2.number_input("Followers", 0, key="followers")
            follows = c2.number_input("Following", 0, key="follows")
        feats = profile_to_features(username, full_name, bio, url, private,
                                    posts, followers, follows, has_pic)
        with right:
            st.markdown('<div class="section-label">Profile under investigation</div>', unsafe_allow_html=True)
            st.markdown(profile_card(username, full_name, bio, url, private, posts, followers, follows,
                                     has_pic, feats), unsafe_allow_html=True)
            st.caption("Red tags are signals the training data associates with fake accounts; green tags with "
                       "genuine ones. The app never contacts Instagram: it scores the details you type in, so the "
                       "profile picture and post tiles are placeholders, not real images.")
    else:
        cols = st.columns(4)
        feats = {f: cols[i % 4].number_input(f, value=0.0) for i, f in enumerate(FEATURES)}
    x = pd.DataFrame([feats])[FEATURES]

    st.markdown('<div class="section-label" style="margin-top:18px">Verdict</div>', unsafe_allow_html=True)
    out = st.columns(2)
    for col, config in zip(out, ["balanced", "imbalanced"]):
        if (config, model_name) not in models:
            col.warning(f"No {config} model saved")
            continue
        model, meta = models[(config, model_name)]
        p = float(model.predict_proba(x)[0, 1])
        t = meta["tuned_threshold"] if use_tuned else threshold
        col.markdown(verdict_card(CFG_TITLE[config], CFG_DESC[config], p, t, meta["tuned_threshold"]),
                     unsafe_allow_html=True)
        contrib = contributions(model, model_name, x)
        if model_name == "rf":
            col.caption("Random Forest: overall feature importance (the same for every account).")
        else:
            col.caption("What pushed this score: positive = towards fake, negative = towards genuine "
                        + ("(log-odds)." if model_name == "xgb" else "(coefficient \u00d7 standardised value)."))
        cdf = contrib.rename("contribution").rename_axis("feature").reset_index()
        cdf["direction"] = np.where(cdf.contribution > 0, "towards fake", "towards genuine")
        col.altair_chart(alt.Chart(cdf).mark_bar().encode(
            x=alt.X("contribution:Q", title=None),
            y=alt.Y("feature:N", sort=list(cdf.feature), title=None,
                     axis=alt.Axis(labelOverlap=False, labelLimit=200)),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["towards fake", "towards genuine"],
                                                           range=["#ed4956", "#0095f6"]),
                            legend=alt.Legend(orient="bottom", title=None)),
        ).properties(height=340))
    st.info("Why can Models A and B disagree? Same algorithm, same 11 features, different training data. "
            "Model A learned from 287 fake accounts (half its data); Model B from only 32 (one in ten, weighted up "
            "during training). From different examples they learned different rules, so the same profile can get "
            "different scores. The bars above show which features each model relied on for this account. "
            "On live Instagram data, Model B flagged fewer real users.")
    with st.expander("Feature values used"):
        st.dataframe(x.T.rename(columns={0: "value"}))

with tab_perf:
    test_path = DATA / "test.csv"
    if not test_path.exists():
        st.info("Put test.csv in data/ to see threshold curves.")
    else:
        test = pd.read_csv(test_path)
        seed_share = st.select_slider("Fake share in the evaluation set", [0.5, 0.25, 0.1, 0.05], 0.1)
        genuine = test[test[LABEL] == 0]
        n_fake = max(1, round(len(genuine) * seed_share / (1 - seed_share)))
        evalset = pd.concat([genuine, test[test[LABEL] == 1].sample(n=min(n_fake, (test[LABEL] == 1).sum()),
                                                                  random_state=0)])
        rows = []
        for config in ["balanced", "imbalanced"]:
            if (config, model_name) not in models:
                continue
            model, _ = models[(config, model_name)]
            prob = model.predict_proba(evalset[FEATURES])[:, 1]
            for t in np.linspace(0.05, 0.95, 19):
                m = evaluate(evalset[LABEL], prob, t)
                rows.append({"trained_on": {"balanced": "Model A (50% fake)", "imbalanced": "Model B (10% fake)"}[config], "threshold": round(t, 2),
                             "precision": m["precision"], "recall": m["recall"]})
        curves = pd.DataFrame(rows)
        howto("A model flags an account when its score is at or above the <b>threshold</b> (x-axis). "
              "<b>Left:</b> precision, the share of flagged accounts that are really fake. "
              "<b>Right:</b> recall, the share of real fakes that get flagged. "
              "Raising the threshold usually raises precision (fewer false alarms) and lowers recall (more fakes "
              "missed). Move the slider to make fakes rarer: precision falls, because there are more genuine "
              "accounts to mistake for fakes. That is what happens on real Instagram, where about 6% are fake.")
        st.caption(f"Kaggle test set, resampled to {len(genuine)} genuine and {n_fake} fake accounts. "
                   f"Model chosen in the sidebar: {MODEL_NAME[model_name]}.")
        c1, c2 = st.columns(2)
        c1.write("Precision by threshold")
        c1.line_chart(curves.pivot(index="threshold", columns="trained_on", values="precision"))
        c2.write("Recall by threshold")
        c2.line_chart(curves.pivot(index="threshold", columns="trained_on", values="recall"))
    if (RESULTS / "summary.csv").exists():
        with st.expander("Full Kaggle results (summary.csv)"):
            st.dataframe(pd.read_csv(RESULTS / "summary.csv"))

with tab_live:
    live_path = RESULTS / "live_results.csv"
    if not live_path.exists():
        st.info("Run notebooks/03_evaluate_live.ipynb to create results/live_results.csv.")
    else:
        live = pd.read_csv(live_path)
        n_gen, n_fake = int(live.fp.iloc[0] + live.tn.iloc[0]), int(live.tp.iloc[0] + live.fn.iloc[0])
        howto(f"How the saved {MODEL_NAME[model_name]} models did on {n_gen + n_fake} real Instagram accounts that "
              f"we labeled by hand ({n_fake} fake, {n_gen} genuine). <b>Fakes caught</b>: higher is better. "
              f"<b>Genuine flagged</b>: real people wrongly called fake, lower is better. <b>Precision</b>: share of "
              f"flags that were right. Change the model or the tuned-threshold switch in the sidebar to compare.")
        kind = "tuned" if use_tuned else "default_0.5"
        cols = st.columns(2)
        for col, config in zip(cols, ["balanced", "imbalanced"]):
            r = live[(live.model == model_name) & (live.trained_on == config) & (live.threshold_type == kind)]
            if r.empty:
                continue
            r = r.iloc[0]
            col.subheader(f"{CFG_TITLE[config]} (threshold {r.threshold:.2f})")
            a, b, c = col.columns(3)
            a.metric("Fakes caught", f"{int(r.tp)} / {n_fake}")
            b.metric("Genuine flagged", f"{int(r.fp)} / {n_gen}")
            c.metric("Precision", f"{r.precision:.2f}")
            col.caption(f"About {r.fp / max(r.tp, 1):.1f} genuine accounts flagged for every fake caught.")
        if (RESULTS / "live_pr_curves.png").exists():
            st.markdown("**Precision-recall curves: live sample vs Kaggle**")
            howto("Each curve shows one model's precision (up) against recall (right) as its threshold moves from "
                  "strict to lenient. The closer a curve stays to the top-right corner, the better. "
                  "<b>Left panel, live data:</b> curves drop quickly, because catching more fakes costs many false "
                  "alarms. <b>Right panel, Kaggle:</b> curves stay near the top. The gap between the two panels is "
                  "the project's main finding. Solid lines = Model A, dashed = Model B; AP in the legend = PR-AUC; "
                  "the dotted grey line is a random guess.")
            st.image(str(RESULTS / "live_pr_curves.png"))
        with st.expander("All live results"):
            st.dataframe(live)