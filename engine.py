"""Discovery engine logic. No Streamlit code in here, so it can be tested alone.

Flow: load or collect reviews -> clean -> tag with an LLM -> validate the tags
-> score opportunities -> check against a hand labelled golden set.
"""
import hashlib, json, os, re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "tag_cache.jsonl")

# Draft codebook v0. Built from a small first read, so treat it as a hypothesis.
# Edit it in the app. Each theme points at a branch of the R90 tree.
CODEBOOK = {
    "price_surprise": "Price shown early differs from price at checkout or on arrival, extra charges, fees after booking",
    "late_or_cancelled": "Professional late, no show, rescheduled or cancelled by the company or professional, cancellation fees",
    "package_lock_in": "Prepaid plan, package or subscription that is hard to use up or locks the customer in",
    "support_dead_end": "Support or bot cannot solve it, repeated explaining, refund or warranty not honoured",
    "quality_or_damage": "Work not done well, stains left, damage to appliances or furniture",
    "availability_coverage": "Cannot find a slot, area not served, professional not available when wanted",
    "satisfied_or_repeat": "Happy with the job, or says they will or did book again",
    "switched_elsewhere": "Mentions another app, a local professional or doing it themselves instead",
    "professional_conduct": "Rude, unhygienic or unprofessional behaviour by the professional who came to do the job",
    "other": "None of the above",
}

BRANCH = {  # theme -> branch of the R90 tree it most affects (author judgement)
    "price_surprise": "choose",
    "late_or_cancelled": "complete",
    "package_lock_in": "choose",
    "support_dead_end": "trust_carryover",
    "quality_or_damage": "trust_carryover",
    "availability_coverage": "complete",
    "satisfied_or_repeat": "recall",
    "switched_elsewhere": "choose",
    "professional_conduct": "trust_carryover",
    "other": "other",
}

TAG_FIELDS = ["primary_theme", "category", "stated_return_intent",
              "nothing_went_wrong", "alternative_mentioned"]


RETURN_INTENTS = ("will_not_return", "will_return", "not_stated")
CATEGORIES = ("cleaning", "ac", "salon", "plumbing", "electrical", "appliance", "painting",
              "maid_or_instahelp", "other", None)


def build_prompt(codebook):
    themes = "\n".join(f"- {k}: {v}" for k, v in codebook.items())
    return f"""You tag one public comment about a home services app in India.
Return a JSON object only. Use null when the text does not say. Never guess.

primary_theme: exactly one id from this list
{themes}
If the main complaint is that support could not fix a problem, use support_dead_end, even if lateness or another problem happened first.
category: cleaning | ac | salon | plumbing | electrical | appliance | painting | maid_or_instahelp | other | null
stated_return_intent: will_not_return | will_return | not_stated
  Use will_return or will_not_return ONLY if the writer says that they themselves will or will not use the service again.
  Anger, praise, telling others not to use the company, or "would not recommend" are all not_stated.
nothing_went_wrong: true | false  (false if the writer mentions any complaint at all, including one about support or the chatbot)
alternative_mentioned: short text such as a competitor or local option, or null
evidence_quote: an exact copy of the words from the comment that support primary_theme
confidence: number from 0 to 1
"""


def clean(text):
    # 10 digit numbers (also glued to words) and +91 numbers written with spaces or dashes
    text = re.sub(r"\+91(?:[\s\-]?\d){10}(?!\d)|(?<!\d)(?:\d{10}|[6-9]\d{4}[\s\-]\d{5})(?!\d)",
                  "[phone]", str(text))
    text = re.sub(r"\S+@\S+", "[email]", text)
    return re.sub(r"\s+", " ", text).strip()


LIVE = os.path.join(HERE, "data", "live_reviews.csv")


def load_data():
    """Collected reviews if they exist, otherwise the seed files."""
    if os.path.exists(LIVE):
        return prepare(pd.read_csv(LIVE))
    return load_seed()


def load_seed():
    frames = []
    for name in ("seed_trustpilot.csv", "seed_playstore.csv"):
        p = os.path.join(HERE, name)
        if os.path.exists(p):
            frames.append(pd.read_csv(p))
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["id", "source", "url", "date", "rating", "text"])
    return prepare(df)


def prepare(df):
    df = df.copy()
    df["text"] = df["text"].map(clean)
    df = df[df["text"].str.len() >= 15]
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    return df


def collect_live(apify_token, max_each=500):
    """Pull public reviews through Apify actors. Needs a token and uses paid events."""
    from decimal import Decimal
    from apify_client import ApifyClient
    client = ApifyClient(apify_token)
    rows = []
    run = client.actor("automation-lab/trustpilot").call(run_input={
        "companyUrls": ["https://www.trustpilot.com/review/urbanclap.com",
                        "https://www.trustpilot.com/review/www.urbancompany.com"],
        "maxReviewsPerCompany": max_each}, max_total_charge_usd=Decimal("1.20"))
    for i in client.dataset(run.default_dataset_id).iterate_items():
        rows.append({"id": "tp_" + i["reviewId"], "source": "trustpilot", "url": i.get("reviewUrl", ""),
                     "date": str(i.get("publishedDate", ""))[:10], "rating": i.get("rating"),
                     "text": f'{i.get("title") or ""}. {i.get("text") or ""}'})
    run = client.actor("neatrat/google-play-store-reviews-scraper").call(run_input={
        "appIdOrUrl": "com.urbanclap.urbanclap", "maxReviews": max_each,
        "sortBy": "newest", "uniqueOnly": True}, max_total_charge_usd=Decimal("0.40"))
    for i in client.dataset(run.default_dataset_id).iterate_items():
        rows.append({"id": "ps_" + str(i["reviewId"]), "source": "playstore", "url": "",
                     "date": str(i.get("date", ""))[:10], "rating": i.get("rating"),
                     "text": i.get("body") or ""})
    return prepare(pd.DataFrame(rows))


# ---------- tagging ----------

def _key(text, codebook):
    # the whole prompt is part of the key, so changing its wording re-tags instead of reusing old answers
    return hashlib.sha1((text + build_prompt(codebook)).encode()).hexdigest()


def _load_cache():
    cache = {}
    if os.path.exists(CACHE):
        for line in open(CACHE, encoding="utf-8"):
            try:
                d = json.loads(line)
                cache[d["_k"]] = d
            except Exception:
                pass
    return cache


def stub_tag(text, codebook):
    """Keyword rules. Only for demo mode when no API key is set. Not the real engine."""
    t = text.lower()
    rules = [("price_surprise", ["price", "charge", "cost", "expensive", "fee", "rs"]),
             ("late_or_cancelled", ["cancel", "late", "resched", "no show", "did not come", "didn't reach"]),
             ("package_lock_in", ["package", "plan", "prepaid", "subscription", "scheme"]),
             ("support_dead_end", ["support", "refund", "warranty", "customer care", "bot"]),
             ("quality_or_damage", ["damage", "stain", "not clean", "poor work", "bad service", "worst"]),
             ("availability_coverage", ["not available", "area", "slot", "coverage", "can't book"]),
             ("switched_elsewhere", ["snabbit", "local", "shifting to", "another app"])]
    theme = "other"
    for name, words in rules:
        if name in codebook and any(re.search(r"\b" + re.escape(w) + r"\b", t) for w in words):
            theme = name
            break
    if theme == "other" and any(w in t for w in ["good", "excellent", "nice", "best", "happy", "satisfied"]):
        theme = "satisfied_or_repeat" if "satisfied_or_repeat" in codebook else "other"
    return {"primary_theme": theme, "category": None,
            "stated_return_intent": "will_not_return" if re.search(r"never|don't use|avoid|not going to use", t) else "not_stated",
            "nothing_went_wrong": theme == "satisfied_or_repeat", "alternative_mentioned": None,
            "evidence_quote": text[:80], "confidence": 0.3, "mode": "stub"}


def llm_tag(client, model, prompt, text):
    r = client.chat.completions.create(
        model=model, temperature=0, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": prompt}, {"role": "user", "content": text}])
    d = json.loads(r.choices[0].message.content)
    d["mode"] = "llm"
    return d


def validate(tag, text, codebook):
    """Reject made up evidence and unknown themes instead of trusting the model."""
    norm = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()
    q = tag.get("evidence_quote") or ""
    tag["quote_valid"] = bool(q) and norm(q) in norm(text)
    if tag.get("primary_theme") not in codebook:
        tag["primary_theme"] = "other"
        tag["theme_corrected"] = True
    # the model sometimes puts a value from one field into another, so check each fixed list
    if tag.get("stated_return_intent") not in RETURN_INTENTS:
        tag["stated_return_intent"] = "not_stated"
        tag["intent_corrected"] = True
    if tag.get("category") not in CATEGORIES:
        tag["category"] = None
    nf = tag.get("nothing_went_wrong")
    tag["nothing_went_wrong"] = nf is True or str(nf).strip().lower() == "true"
    return tag


def tag_texts(texts, codebook, api_key=None, model=None, workers=6):
    model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    cache, prompt = _load_cache(), build_prompt(codebook)
    client = None
    if api_key:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)

    def one(text):
        k = _key(text, codebook)
        if client and k in cache and cache[k].get("mode") == "llm":
            return validate(dict(cache[k]), text, codebook)
        try:
            tag = llm_tag(client, model, prompt, text) if client else stub_tag(text, codebook)
        except Exception as e:
            tag = dict(stub_tag(text, codebook), error=re.sub(r"sk-\S+", "[key]", str(e))[:120])
        tag = validate(tag, text, codebook)
        tag["_k"] = k
        return tag

    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(one, texts))
    if client:
        with open(CACHE, "a", encoding="utf-8") as f:
            for t in out:
                if t.get("mode") == "llm" and t["_k"] not in cache:
                    f.write(json.dumps(t, ensure_ascii=False) + "\n")
    return out


def tag_frame(df, codebook, **kw):
    tags = pd.DataFrame(tag_texts(df["text"].tolist(), codebook, **kw))
    return pd.concat([df.reset_index(drop=True), tags], axis=1)


# ---------- bias handling ----------

def star_weights(df, target_mix):
    """Weight each review so the star mix matches target_mix (dict star -> share).
    This fixes the star skew of a sample. It cannot fix who chooses to post."""
    mix = df["rating"].value_counts(normalize=True)
    w = df["rating"].map(lambda s: target_mix.get(int(s), 0) / mix.get(s, np.nan))
    return w.fillna(0.0).clip(upper=25.0)


# ---------- opportunity scoring ----------

# professional_conduct has no judgement values yet, so it is tagged and counted but not ranked
DEFAULT_JUDGEMENT = pd.DataFrame({
    "theme": [k for k in CODEBOOK if k not in ("other", "satisfied_or_repeat", "professional_conduct")],
    "metric_link": [3, 4, 3, 4, 4, 4, 3],      # 1 to 5, how directly it moves R90
    "allowed_fix": [0.2, 0.8, 0.3, 1.0, 0.6, 0.7, 0.8],  # 0 to 1, solvable with no price, offer or pro changes
    "ai_fit": [0.4, 0.6, 0.3, 0.9, 0.5, 0.7, 0.7],       # 0 to 1, does AI add something a static screen cannot
})


def opportunity_table(tagged, judgement, weights, row_weights=None):
    d = tagged.copy()
    d["w"] = 1.0 if row_weights is None else row_weights.reindex(d.index).fillna(0).values
    total = d["w"].sum() or 1
    nsrc = d["source"].nunique() or 1
    nf = d["nothing_went_wrong"].fillna(False).astype(bool)
    base_churn = (d["w"] * (d["stated_return_intent"] == "will_not_return")).sum() / total
    base_nf = (d["w"] * nf).sum() / total
    K = 5  # pull small themes toward the overall rate so one review cannot top the table
    rows = []
    for _, j in judgement.iterrows():
        m = d[d["primary_theme"] == j["theme"]]
        mw = m["w"].sum()
        n = len(m)
        churn_x = (m["w"] * (m["stated_return_intent"] == "will_not_return")).sum()
        nf_x = (m["w"] * nf.loc[m.index]).sum()
        rows.append({"theme": j["theme"], "mentions": n, "low_sample": n < 5,
                     "reach": mw / total,
                     "independence": m["source"].nunique() / nsrc,
                     "churn_signal": (churn_x + base_churn * K) / (mw + K),
                     "no_fault_share": (nf_x + base_nf * K) / (mw + K),
                     "metric_link": j["metric_link"] / 5, "allowed_fix": j["allowed_fix"], "ai_fit": j["ai_fit"]})
    t = pd.DataFrame(rows)
    t["reach_n"] = t["reach"] / (t["reach"].max() or 1)
    t["score"] = (weights["reach"] * t["reach_n"] + weights["churn"] * t["churn_signal"]
                  + weights["link"] * t["metric_link"] + weights["allowed"] * t["allowed_fix"]
                  + weights["ai"] * t["ai_fit"] + weights["independence"] * t["independence"])
    return t.sort_values("score", ascending=False).reset_index(drop=True)


def sensitivity(tagged, judgement, row_weights=None, draws=300, seed=1):
    """How often does each theme land in the top 3 when the weights change at random."""
    rng = np.random.default_rng(seed)
    keys = ["reach", "churn", "link", "allowed", "ai", "independence"]
    counts = {}
    for _ in range(draws):
        w = dict(zip(keys, rng.dirichlet(np.ones(len(keys)))))
        for th in opportunity_table(tagged, judgement, w, row_weights)["theme"].head(3):
            counts[th] = counts.get(th, 0) + 1
    return pd.Series(counts).div(draws).sort_values(ascending=False).rename("share_of_draws_in_top3")


# ---------- golden set ----------

def golden_template(tagged, n=25, seed=7):
    """Blind sheet to label by hand. Engine output is left out on purpose."""
    s = tagged.sample(min(n, len(tagged)), random_state=seed)[["id", "source", "text"]].copy()
    for f in TAG_FIELDS:
        s[f] = ""
    return s


def golden_score(golden, tagged):
    golden = golden.drop(columns=["text", "source"], errors="ignore")
    m = golden.merge(tagged, on="id", suffixes=("_you", "_engine"))
    out, misses = [], []
    norm = lambda v: "null" if pd.isna(v) or str(v).strip() == "" else str(v).strip().lower()
    for f in TAG_FIELDS:
        a, b = f + "_you", f + "_engine"
        if a not in m or b not in m:
            continue
        done = m[~m[a].isna() & (m[a].astype(str).str.strip() != "")]
        agree = sum(norm(x) == norm(y) for x, y in zip(done[a], done[b]))
        out.append({"field": f, "labelled": len(done), "agree": agree,
                    "rate": agree / len(done) if len(done) else np.nan})
        for _, r in done.iterrows():
            if norm(r[a]) != norm(r[b]):
                misses.append({"id": r["id"], "field": f, "your_label": r[a],
                               "engine_label": r[b], "text": r["text"][:140], "failure_type": ""})
    return pd.DataFrame(out), pd.DataFrame(misses)
