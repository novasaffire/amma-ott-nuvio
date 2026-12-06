# Amma's Cinema — Reddit-Curated Indian OTT Addon for Nuvio (Android TV)

A zero-cost, self-updating **Nuvio / Stremio catalog addon** built specifically for Mom's Android TV movie nights.

### What It Does Automatically
- **Tracks Indian OTT releases only** (via JustWatch India GraphQL — Trending, Popular, High-Rated `IMDb ≥ 6.8`, complete Netflix India pass, & New OTT drops — plus OTTplay India; no theatre/CAM prints or stand-up specials).
- **Resolves missing IMDb IDs, exact Netflix India audio tracks & Cinemeta primary languages** with persistent disk caches (`data/netflix_audio_cache.json`, `data/cinemeta_cache.json`, `data/megathread_cache.json`) so brand-new Netflix/regional titles (like *Scene*, *Premada Oorali*, *Maharaja*, *Meiyazhagan*, *Baththa*, *Mandaadi*) are verified accurately in seconds.
- **Enforces Mom's exact language & audio rules:**
  - **Kannada (`kn`)**: Always eligible (with native Kannada priority + reserved seats in every year tier).
  - **Telugu (`te`) & Hindi (`hi`)**: Always eligible (Mom understands 70–90%!), with a bonus badge when Kannada dub is also available.
  - **Malayalam (`ml`) & Tamil (`ta`)**: **Strictly included ONLY when Kannada dubbed audio is verified on OTT** (via JustWatch OTT audio tracks, live Netflix India title page probes, OTTplay Kannada catalog, or your manual override).
- **Reads real Indian movie subreddits** (`r/ChitraLoka`, `r/tollywood`, `r/MoviesTelugu`, `r/MalayalamMovies`, `r/kollywood`, `r/bollywood`, `r/IndianOTTbestof`, `r/IndianCinema`) using a complete 2024–present official review megathread index + date-bounded Arctic Shift & PullPush archive fallback, targeting each movie's **single main official review megathread** and extracting top-voted audience reviews.
- **Prioritizes newer Indian OTT drops in decreasing year order** (`2026 → 2025 → 2024 → classics`) across discovery, scoring, and catalog rows, while skipping low-rated trending flops so genuine hits get scored first.
- **Scores for Mom's taste using Gemini 4 Hydrogen** (`gemini-4-hydrogen`, with automatic free-tier fallback to `gemini-3.8-flash` / `gemini-3.5-flash-lite` / `gemini-flash-latest`):
  - Loves: family entertainers, comedies, feel-good dramas, gripping thrillers/mysteries, romance, supernatural/horror-comedy, and **fun action/mass entertainers that also have comedy & story** (like *Jailer 2*, *Doctor*, *Aavesham*).
  - Filters out: heavy gore/extreme violence, explicit/vulgar content, very slow/depressing art-house films, and mindless non-stop fighting action flicks.
- **Generates 6 clean Nuvio rows + a Companion Web Dashboard** hosted for **\$0/month on GitHub Pages**:
  1. **Start Here • Top Picks for Amma** *(best 2026–2024 OTT hits + timeless classics)*
  2. **New on OTT • Reddit Approved** *(strictly ordered 2026 → 2025 → 2024)*
  3. **All-Time Entertainers** *(rotates weekly so her TV home screen stays fresh!)*
  4. **Feel-Good, Comedy & Family**
  5. **Gripping Thrillers & Mysteries**
  6. **Fun Action, Mass & Supernatural**

---

## 5-Minute Free Deployment (GitHub Actions + GitHub Pages)

1. **Create a free Gemini API key** at [Google AI Studio](https://aistudio.google.com/apikey).
2. **Push this folder to a public GitHub repository** (e.g., `amma-ott-nuvio`).
3. **Add your secret:**
   - Go to **Repo Settings → Secrets and variables → Actions → New repository secret**
   - Name: `GEMINI_API_KEY` → paste your Gemini API key.
   - *(Optional)* Add `TMDB_API_KEY` (free at themoviedb.org) for extra original-language verification on Netflix titles.
4. **Enable GitHub Pages:**
   - Go to **Repo Settings → Pages**
   - Source: **Deploy from a branch** → Branch: `main`, Folder: `/docs` → **Save**.
5. **Run it once right now:**
   - Go to the **Actions** tab → **Update Amma's Cinema Nuvio Catalog** → click **Run workflow**.
   - From then on, it auto-updates every **Wednesday & Saturday at 08:00 IST**!

---

## Setting Up Mom's Nuvio Android TV Profile

1. Open your companion dashboard at:
   `https://<your-username>.github.io/<your-repo>/`
2. Click **Copy Nuvio URL** (`https://<your-username>.github.io/<your-repo>/manifest.json`).
3. In **Nuvio on Android TV**:
   - Create a dedicated **Mom** profile so her home screen only shows these curated rows.
   - Open **Addons → Add/Install Addon** and paste the `manifest.json` URL.
   - Open **Settings → Player → Preferred Audio Language** and set it to **Kannada**.

---

## Local Testing & Manual Controls

### Run Locally
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run with your Gemini API key:
export GEMINI_API_KEY="your-key-here"
python3 -m src.pipeline --max-score 120

# Optional: refresh historical 2024+ official Reddit megathread index:
python3 -m src.pipeline --backfill-megathreads

# Or preview locally right now on your LAN / TV:
python3 -m src.serve_local --port 8787
```

### Mark Movies Watched, Pin Favorites, or Override Kannada Dubs
Edit `config/overrides.json` (you can copy any movie's IMDb ID right from the dashboard):
- `watched_imdb_ids`: Hide movies Mom already watched.
- `blocked_imdb_ids`: Permanently hide any movie you don't want shown.
- `pinned_recent` / `pinned_classics`: Pin specific movies to the very front of a row.
- `kannada_dub_confirmed_imdb_ids`: Manually confirm a Tamil/Malayalam movie has Kannada audio if OTT trackers missed it.

After editing `overrides.json`, run `python3 -m src.pipeline --rebuild-only` (or trigger the GitHub Action with `rebuild_only: true`) to update `docs/` in under a second!
