---
title: Home services discovery engine
sdk: docker
app_port: 8501
pinned: false
---
# Discovery engine

I built this Streamlit app to study why home services customers do not book again. It reads public reviews, tags them, scores themes and checks itself against a hand labelled golden set.

## Deploy on Streamlit Community Cloud
1. Create a new GitHub repo and upload the files in this folder. Leave out `.env`.
2. Go to share.streamlit.io, choose New app, pick the repo and set the main file to `app.py`.
3. Open Advanced settings, then Secrets, and paste:
   ```
   OPENAI_API_KEY = "your key"
   APIFY_TOKEN = "your token"
   ```
4. Deploy. Set the app to public so mentors can open the link.

Keys live only in Secrets. I never commit them to the repo.

## Optional settings (same Secrets box)
- `OPENAI_MODEL` model name for tagging (default gpt-4o-mini)
- `MAX_TAG_PER_RUN` cap on reviews tagged per click (default 900)
- `MAX_TRY_PER_SESSION` cap on pasted comments per visitor (default 30)

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
Without an OpenAI key the app runs in offline mode: rule-based tags, no API call.
