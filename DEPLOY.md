# Deploy checklist

## 1. Push to GitHub (new repo or your existing NovaTech repo)
```bash
git init
git add .
git commit -m "NovaTech RAG"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```
Check first that `.env` is NOT listed by `git status` (it is in `.gitignore`). If you ever pasted a
token or API key anywhere in a repo or README, revoke it and create a new one.

In README.md replace `<your-username>/<your-repo>` in the CI badge line with your real GitHub path. After the first push, open the repo's Actions tab: the CI run should turn green (a few minutes). If it is red, open the run, copy the error and send it to me.

## 2. Deploy the UI on Streamlit Community Cloud (free)
1. share.streamlit.io → New app → pick the repo, branch `main`, main file `app.py`.
2. Advanced settings → Secrets: `GROQ_API_KEY = "your_key"`
3. Deploy. First start downloads the embedding model, so it can take a few minutes.
4. Open the app, click **Index _data/ folder**, ask a question, and confirm the answer cites a file and page.

Note: the server's disk is temporary, so the index is rebuilt after a restart. Use the sample/`_data` button
for demos. (For permanent storage, deploy the Docker image on a host with a persistent volume.)

## 3. Before you put it on the resume
- [ ] Run `python evaluate.py --docs _data --answers` on YOUR documents and fill the README results table
- [ ] Screenshots of all four tabs in `docs/` and linked in the README
- [ ] Live demo link and GitHub link work from a private/incognito window
- [ ] README states the real LLM model (see `GROQ_MODEL`)
