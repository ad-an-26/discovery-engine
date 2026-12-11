import json, os

import pandas as pd
import streamlit as st

import engine as E

st.set_page_config(page_title="Home services discovery engine", layout="wide")


def secret(name):
    if os.environ.get(name):
        return os.environ[name]
    try:
        return st.secrets[name]
    except Exception:
        return None


OPENAI_KEY, APIFY_TOKEN = secret("OPENAI_API_KEY"), secret("APIFY_TOKEN")
MAX_TAG_PER_RUN = int(os.environ.get("MAX_TAG_PER_RUN", 900))
MAX_TRY_PER_SESSION = int(os.environ.get("MAX_TRY_PER_SESSION", 30))

ss = st.session_state
ss.setdefault("df", E.load_data())
ss.setdefault("codebook", dict(E.CODEBOOK))
ss.setdefault("tagged", None)
ss.setdefault("tries", 0)

st.title("Why do home services customers not book again?")
st.caption("A discovery engine over public reviews. It collects, tags, scores and shows its own limits. "
           + ("LLM tagging is ON." if OPENAI_KEY else "Demo mode: no API key set, so tagging uses simple keyword rules."))

tabs = st.tabs(["How it works", "1 Data", "2 Tag", "3 Themes and opportunities",
                "4 Bias check", "5 Golden set", "6 Try a comment"])

# ---------------------------------------------------------------- how it works
with tabs[0]:
    st.markdown("""
**Pipeline:** collect public reviews, clean them, tag each one with a fixed schema, check every tag, then
score themes against the business metric (share of customers who book again within 90 days).

1. **Collect.** Public Trustpilot and Google Play reviews through Apify. A seed sample ships with the app.
2. **Clean.** Remove phone numbers and emails, drop duplicates and very short text.
3. **Tag.** One LLM call per review returns a theme from the codebook, category, stated return intent, whether
   anything went wrong, and an exact evidence quote.
4. **Check.** A tag is flagged if the evidence quote is not really in the review or the theme is not in the codebook.
5. **Score.** Each theme gets a score from reach, stated churn, link to the metric, whether it can be fixed within
   the rules (no price, offer or professional changes) and whether AI adds something. Weights are yours to change.
6. **Test the engine.** Label a blind sample by hand. The engine's agreement with you is reported per field.

**Two biases, and what this does about them**
- *People with a bad experience post more.* Sources are kept apart, reviews can be reweighted to a target star mix,
  and each theme shows how often the writer said nothing went wrong.
- *Customers who quietly never came back leave no trace.* No review set can show them. The engine says so and
  expects interviews and need moment threads to fill that gap.

The codebook here is a first draft built from a small read. Edit it in tab 2 and rerun.
""")

# ---------------------------------------------------------------- data
with tabs[1]:
    df = ss.df
    c1, c2, c3 = st.columns(3)
    c1.metric("Reviews loaded", len(df))
    c2.metric("Sources", df["source"].nunique())
    c3.metric("Date range", f'{df["date"].min()} to {df["date"].max()}')
    st.dataframe(df.groupby("source").agg(reviews=("id", "count"), avg_stars=("rating", "mean")).round(2))
    if os.path.exists(E.LIVE):
        st.caption("Showing collected public reviews from data/live_reviews.csv.")
    else:
        st.caption("The seed is a small sample and the Trustpilot part is sorted by rating, so it is not random. "
                   "Pull live data for the full set.")
    if APIFY_TOKEN:
        n = st.number_input("Reviews per source", 50, 1000, 300, 50)
        if st.button("Collect live reviews (uses Apify credit)"):
            with st.spinner("Collecting, this can take a couple of minutes"):
                ss.df = E.collect_live(APIFY_TOKEN, int(n))
                ss.tagged = None
            st.rerun()
    else:
        st.info("Set APIFY_TOKEN to enable live collection.")
    st.dataframe(df[["source", "date", "rating", "text"]], height=300)

# ---------------------------------------------------------------- tag
with tabs[2]:
    st.markdown("**Codebook.** One theme per line as `id: description`. Changing it re-tags from scratch.")
    raw = st.text_area("Codebook", "\n".join(f"{k}: {v}" for k, v in ss.codebook.items()), height=220)
    cb = {}
    for line in raw.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            cb[k.strip()] = v.strip()
    n = st.slider("How many reviews to tag", 20, min(MAX_TAG_PER_RUN, max(20, len(ss.df))),
                  min(100, MAX_TAG_PER_RUN))
    if st.button("Tag reviews"):
        ss.codebook = cb
        sample = ss.df.sample(min(n, len(ss.df)), random_state=3)
        with st.spinner("Tagging"):
            ss.tagged = E.tag_frame(sample, cb, api_key=OPENAI_KEY)
    if ss.tagged is not None:
        t = ss.tagged
        failed = int(t["error"].notna().sum()) if "error" in t else 0
        if failed:
            st.warning(f"The LLM call failed for {failed} of {len(t)} reviews. Those tags come from simple "
                       "keyword rules, not the model.")
        a, b, c = st.columns(3)
        a.metric("Tagged", len(t))
        b.metric("Evidence quote found in review", f'{t["quote_valid"].mean():.0%}')
        c.metric("Mode", t["mode"].iloc[0])
        st.dataframe(t[["source", "rating", "text", "primary_theme", "stated_return_intent",
                        "nothing_went_wrong", "quote_valid"]], height=320)
    else:
        st.info("Nothing tagged yet.")

# ---------------------------------------------------------------- themes
with tabs[3]:
    t = ss.tagged
    if t is None:
        st.info("Tag some reviews first.")
    else:
        st.markdown("**Judgement inputs.** These three columns are my own calls, not data. Change them and see what moves.")
        j = st.data_editor(E.DEFAULT_JUDGEMENT[E.DEFAULT_JUDGEMENT["theme"].isin(ss.codebook)], hide_index=True)
        cols = st.columns(6)
        w = {k: cols[i].slider(k, 0.0, 1.0, v, 0.05) for i, (k, v) in enumerate(
            {"reach": 0.25, "churn": 0.2, "link": 0.15, "allowed": 0.2, "ai": 0.1, "independence": 0.1}.items())}
        rw = ss.get("row_weights")
        table = E.opportunity_table(t, j, w, rw)
        st.dataframe(table.round(2), hide_index=True)
        st.bar_chart(table.set_index("theme")["score"])
        st.markdown("**Does the ranking survive different weights?** Share of 300 random weight sets in which "
                    "a theme lands in the top 3:")
        st.dataframe(E.sensitivity(t, j, rw).round(2))
        st.caption("A theme that wins only under one weighting is a weak finding. "
                   "`no_fault_share` shows how often the writer said nothing went wrong. "
                   "Counts here come from a small sample, so read them as a direction, not a percentage.")
        st.markdown("**Evidence for a theme**")
        pick = st.selectbox("Theme", table["theme"])
        for _, r in t[t["primary_theme"] == pick].head(8).iterrows():
            st.markdown(f'> {r["text"][:300]}  \n*{r["source"]}, {r["rating"]} stars*')

# ---------------------------------------------------------------- bias
with tabs[4]:
    d = ss.df
    st.markdown("**Star mix by source.** Public posts lean to the extremes.")
    st.dataframe(pd.crosstab(d["source"], d["rating"], normalize="index").round(2))
    st.markdown("**Reweight to a target star mix.** Replace the placeholder with the real store histogram.")
    cols = st.columns(5)
    default = {5: 0.80, 4: 0.08, 3: 0.04, 2: 0.02, 1: 0.06}
    target = {s: cols[i].number_input(f"{s} star share", 0.0, 1.0, default[s], 0.01)
              for i, s in enumerate([5, 4, 3, 2, 1])}
    st.caption("The default is a placeholder, not a measured number.")
    if ss.tagged is not None and st.button("Apply weights to the opportunity table"):
        ss.row_weights = E.star_weights(ss.tagged, target)
        st.success("Applied. Go back to tab 3 to compare.")
    if st.button("Clear weights"):
        ss.row_weights = None
    st.warning("Reweighting fixes the star skew of a sample. It cannot recover customers who never posted. "
               "That gap has to be closed with interviews.")

# ---------------------------------------------------------------- golden
with tabs[5]:
    t = ss.tagged
    if t is None:
        st.info("Tag some reviews first.")
    else:
        st.markdown("**Step 1.** Download a blind sheet and label it yourself before looking at engine output.")
        tpl = E.golden_template(t)
        st.download_button("Download sheet to label", tpl.to_csv(index=False), "golden_to_label.csv")
        st.markdown("**Step 2.** Upload it after labelling.")
        up = st.file_uploader("Labelled sheet", type="csv")
        if up:
            g = pd.read_csv(up).drop(columns=["text", "source"], errors="ignore")
            res, misses = E.golden_score(g, t)
            st.dataframe(res.round(2), hide_index=True)
            st.markdown("**Where the engine disagreed.** Add a failure type to each row.")
            st.dataframe(misses, hide_index=True)
            st.download_button("Download disagreements", misses.to_csv(index=False), "misses.csv")

# ---------------------------------------------------------------- try
with tabs[6]:
    st.markdown("Paste any comment about a home service and see how the engine tags it.")
    txt = st.text_area("Comment", "Booked AC servicing once. Prepaid for a yearly plan but could never get a slot, "
                                  "so now I just call the local mechanic.")
    if st.button("Tag this comment"):
        if ss.tries >= MAX_TRY_PER_SESSION:
            st.error("Session limit reached.")
        else:
            ss.tries += 1
            tag = E.tag_texts([E.clean(txt)], ss.codebook, api_key=OPENAI_KEY)[0]
            tag.pop("_k", None)
            if "error" in tag:
                st.warning("The LLM call failed, so this tag comes from simple keyword rules, not the model.")
            st.json(tag)
            st.caption(f'Branch of the metric tree: {E.BRANCH.get(tag.get("primary_theme"), "other")}')
