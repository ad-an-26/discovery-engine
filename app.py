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
st.caption("I built this to read public reviews about home services. It tags them, scores themes and shows its limits. "
           + ("I tag with an LLM." if OPENAI_KEY else "Offline mode: rule-based tags, no API call."))

tabs = st.tabs(["How it works", "1 Data", "2 Tag", "3 Themes and opportunities",
                "4 Bias check", "5 Golden set", "6 Try a comment"])

# ---------------------------------------------------------------- how it works
with tabs[0]:
    st.markdown("""
**Pipeline:** I collect public reviews, clean them, tag each one with a fixed schema and check every tag. Then
I score themes against the business metric: the share of customers who book again within 90 days.

1. **Collect.** I collect public Trustpilot and Google Play reviews through Apify. A small seed set backs it up.
2. **Clean.** I remove phone numbers and emails. I drop duplicates and very short text.
3. **Tag.** One LLM call per review returns a theme from my codebook, the category, the stated return intent,
   whether anything went wrong and an exact evidence quote.
4. **Check.** I flag a tag if the evidence quote is not in the review or the theme is not in the codebook.
5. **Score.** Each theme gets a score from reach, stated churn, link to the metric, whether it can be fixed within
   the rules (no price, offer or professional changes) and whether AI adds something. You can change the weights.
6. **Test.** I check the engine against a blind sample labelled by hand. It reports agreement per field.

**Two biases and how I handle them**
- *People with a bad experience post more.* I keep sources apart. Reviews can be reweighted to a target star mix.
  Each theme shows how often the writer said nothing went wrong.
- *Customers who quietly never came back leave no trace.* No review set can show them. I need
  interviews and need moment threads to fill that gap.

I built this codebook from a first read of the reviews. Edit it in tab 2 and tag again.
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
        st.caption("These are the public reviews I collected, saved in data/live_reviews.csv.")
    else:
        st.caption("These are seed reviews. The Trustpilot part is sorted by rating, so it is not random. "
                   "Collect live reviews for the full set.")
    if APIFY_TOKEN:
        n = st.number_input("Reviews per source", 50, 1000, 300, 50)
        if st.button("Collect live reviews (uses Apify credit)"):
            with st.spinner("Collecting. This can take a couple of minutes."):
                ss.df = E.collect_live(APIFY_TOKEN, int(n))
                ss.tagged = None
            st.rerun()
    else:
        st.info("Live collection is off because no Apify token is set.")
    st.dataframe(df[["source", "date", "rating", "text"]], height=300)

# ---------------------------------------------------------------- tag
with tabs[2]:
    st.markdown("**My codebook.** One theme per line as `id: description`. If you change it, I tag from scratch.")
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
            st.warning(f"The LLM call failed for {failed} of {len(t)} reviews. Those reviews have "
                       "rule-based tags.")
        a, b, c = st.columns(3)
        a.metric("Tagged", len(t))
        b.metric("Evidence quote found in review", f'{t["quote_valid"].mean():.0%}')
        c.metric("Mode", t["mode"].iloc[0])
        st.dataframe(t[["source", "rating", "text", "primary_theme", "stated_return_intent",
                        "nothing_went_wrong", "quote_valid"]], height=320)
    else:
        st.info("No reviews tagged yet. Press Tag reviews.")

# ---------------------------------------------------------------- themes
with tabs[3]:
    t = ss.tagged
    if t is None:
        st.info("Tag some reviews first.")
    else:
        st.markdown("**Judgement inputs.** I set these three columns by judgement. Change them and see what moves.")
        j = st.data_editor(E.DEFAULT_JUDGEMENT[E.DEFAULT_JUDGEMENT["theme"].isin(ss.codebook)], hide_index=True)
        cols = st.columns(6)
        w = {k: cols[i].slider(k, 0.0, 1.0, v, 0.05) for i, (k, v) in enumerate(
            {"reach": 0.25, "churn": 0.2, "link": 0.15, "allowed": 0.2, "ai": 0.1, "independence": 0.1}.items())}
        rw = ss.get("row_weights")
        table = E.opportunity_table(t, j, w, rw)
        st.dataframe(table.round(2), hide_index=True)
        st.bar_chart(table.set_index("theme")["score"])
        st.markdown("**Does the ranking hold under other weights?** I try 300 random weight sets. This is the "
                    "share where each theme lands in the top 3:")
        st.dataframe(E.sensitivity(t, j, rw).round(2))
        st.caption("A theme that wins under only one weighting is a weak finding. "
                   "`no_fault_share` shows how often the writer said nothing went wrong. "
                   "The counts come from a small set of reviews. Read them as a direction rather than a percentage.")
        st.markdown("**Evidence for a theme**")
        pick = st.selectbox("Theme", table["theme"])
        for _, r in t[t["primary_theme"] == pick].head(8).iterrows():
            st.markdown(f'> {r["text"][:300]}  \n*{r["source"]}, {r["rating"]} stars*')

# ---------------------------------------------------------------- bias
with tabs[4]:
    d = ss.df
    st.markdown("**Star mix by source.** Public posts lean to the extremes.")
    st.dataframe(pd.crosstab(d["source"], d["rating"], normalize="index").round(2))
    st.markdown("**Reweight to a target star mix.** Enter the store's star histogram below.")
    cols = st.columns(5)
    default = {5: 0.80, 4: 0.08, 3: 0.04, 2: 0.02, 1: 0.06}
    target = {s: cols[i].number_input(f"{s} star share", 0.0, 1.0, default[s], 0.01)
              for i, s in enumerate([5, 4, 3, 2, 1])}
    st.caption("I set the starting shares by judgement. They are not measured.")
    if ss.tagged is not None and st.button("Apply weights to the opportunity table"):
        ss.row_weights = E.star_weights(ss.tagged, target)
        st.success("Applied. Go back to tab 3 to compare.")
    if st.button("Clear weights"):
        ss.row_weights = None
    st.warning("Reweighting fixes the star skew of a sample. It cannot recover customers who never posted. "
               "I need interviews to close that gap.")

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
            st.markdown("**Where the engine disagreed.** Download the list and add a failure type to each row.")
            st.dataframe(misses, hide_index=True)
            st.download_button("Download disagreements", misses.to_csv(index=False), "misses.csv")

# ---------------------------------------------------------------- try
with tabs[6]:
    st.markdown("Paste a comment about a home service to see how I tag it.")
    txt = st.text_area("Comment", "Booked AC servicing once. Prepaid for a yearly plan but could never get a slot, "
                                  "so now I just call the local mechanic.")
    if st.button("Tag this comment"):
        if ss.tries >= MAX_TRY_PER_SESSION:
            st.error("You have reached the comment limit for this session.")
        else:
            ss.tries += 1
            tag = E.tag_texts([E.clean(txt)], ss.codebook, api_key=OPENAI_KEY)[0]
            tag.pop("_k", None)
            if "error" in tag:
                st.warning("The LLM call failed, so this is a rule-based tag.")
            st.json(tag)
            st.caption(f'Branch of the metric tree: {E.BRANCH.get(tag.get("primary_theme"), "other")}')
