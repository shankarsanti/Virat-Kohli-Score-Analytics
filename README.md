# Virat Kohli Score Analytics (2008–2026)

A **Data Science & Interactive Analytics** project analysing Virat Kohli's international cricket career (2008–2026) across **ODI**, **Test**, and **T20I** formats using Python, automated visualisations, a responsive HTML/JS live dashboard, and Power BI.

![Dashboard](Virat%20Kohli%20Score%20DashBoard_pages-to-jpg-0001.jpg)

---

## Key Features

- **Live Interactive Dashboard (`output/index.html`)** — Zero external dependencies, works offline and deploys directly to Vercel.
- **Virat Kohli Branding & Round Favicon** — Browser tab title set to **Virat Kohli** with a circular, background-removed Virat Kohli cutout favicon (`favicon.png`, `favicon.ico`, `apple-touch-icon.png`).
- **Locked Responsive Alignment (Mobile & Desktop)** — Clean desktop layout (single-row filter bar, 7-column KPI strip, 3-column chart grid) that adapts smoothly to tablets and phones (zero horizontal overflow, scrollable tables and trend chart, balanced 2-column mobile KPIs).
- **Format Status & Retirement Dates**:
  - **T20I Cricket** — **Retired:** 29 June 2024 *(Debut: 12 Jun 2010 · Final: 29 Jun 2024 vs South Africa, Barbados)*
  - **Test Cricket** — **Retired:** 12 May 2025 · Cap #269 *(Debut: 20 Jun 2011 · Final: 3 Jan 2025 vs Australia, Sydney)*
  - **ODI Cricket** — **Active** *(Playing ODI Specialist · Debut: 18 Aug 2008 · Active through Dec 2026)*
- **Real-Time Filtering** — Filter instantly by **Data Scope** (`All` / `Actual` / `Mock`), **Format** (`All` / `ODI` / `Test` / `T20`), **Year Range** (`2008–2026`), **Opponent**, and **Venue Search**.
- **Interactive Charts & Table** — Runs by Opponent bars, Format Breakdown & Top Grounds, live **Innings by Opponent** donut chart, **Runs per Year** SVG trend chart, and a Top-Innings Log with `ACTUAL`/`MOCK` tags and score badges.
- **12 Static Analytical PNG Charts** — Generated automatically into `output/` (`01_runs_by_opponent.png` through `12_rolling_average.png`).

---

## Data Sources & Transparency

| File | Coverage | Innings | Total Runs | Type |
|------|----------|--------:|-----------:|------|
| `Sources/Source.csv` | 18 Aug 2008 – 14 Jul 2022 | 516 | 23,709 | **Actual** (original CSV, untouched) |
| `Sources/Source_2008_2026_mock.csv` | 18 Aug 2008 – 8 Dec 2026 | 623 | 28,700 | **Actual (516) + Mock continuation (107)** |

> **Mock continuation note (`Aug 2022 – Dec 2026`):** The 107 added rows (`data_type='mock'`) are estimated match-by-match entries aligned with Virat Kohli's career profile:
> - **2022 (Aug–Dec):** Comeback phase; maiden T20I century (`122` vs Afghanistan) & ODI century (`113` vs Bangladesh)
> - **2023:** `2,048` runs, `8` centuries (incl. `186` Test vs Australia & 50th ODI century vs New Zealand)
> - **2024:** `655` runs, `1` Test century vs Australia; **T20I retirement on 29 June 2024**
> - **2025:** `674` runs, `3` ODI centuries; **Test retirement on 12 May 2025 (Cap #269)**
> - **2026:** `17` ODIs, `892` runs, `4` ODI centuries (**ODI specialist through Dec 2026**)
>
> Use the **Data Scope** toggle inside the dashboard (`All` / `Actual` / `Mock`) to switch anytime.

---

## Career Summary

| Metric | Actual CSV (2008–Jul 2022) | Full Profile (2008–2026, incl. mock) |
|--------|---------------------------:|-------------------------------------:|
| **Innings** | 516 | 623 |
| **Total Runs** | 23,709 | 28,700 |
| **Runs / Innings** | 45.95 | 46.07 |
| **Highest Score** | 254 | 254 |
| **Centuries (100+)** | 70 (43 ODI, 27 Test, 0 T20) | **88** (57 ODI, 30 Test, 1 T20) |
| **Half-Cents (50–99)** | 122 | 148 |
| **Ducks (0 runs)** | 32 | 40 |
| **Best Ground** | Mirpur (1,258 runs) | Mirpur (1,329 runs) |

> **Notes:**
> - `Sources/Source.csv` does not include a `Not Out` column, so **Runs per Innings** is computed as `sum(runs) / total_innings`.
> - The original Power BI dashboard image shows `129` (`50's`) and `77` (`100's`), whereas exact counts from `Sources/Source.csv` are `122` (`50–99`) and `70` (`100+`). Matches (`516`), runs (`23,709`), highest (`254`), and average (`45.95`) match identically.

---

## Project Structure

```
Virat-Kohli-Score-Analytics/
├── Sources/
│   ├── Source.csv                         # Original raw dataset (516 actual innings)
│   └── Source_2008_2026_mock.csv          # Extended dataset (516 actual + 107 mock)
├── output/                                # Static deployable site (Vercel outputDirectory)
│   ├── index.html                         # Main dashboard entry (/)
│   ├── dashboard.html                     # Mirror copy (/dashboard)
│   ├── virat_kohli.jpg                    # Cropped Virat Kohli hero portrait
│   ├── favicon.png                        # Round cutout favicon (64×64)
│   ├── favicon.ico                        # Multi-size round favicon (16–64px)
│   ├── apple-touch-icon.png               # Round touch icon (180×180)
│   └── 01..12_*.png                       # 12 analytical charts (2008–2026)
├── analysis.py                            # Full Python pipeline & dashboard generator
├── generate_mock_data.py                  # Rebuilds Source_2008_2026_mock.csv
├── requirements.txt                       # Python dependencies
├── vercel.json                            # Vercel routing & caching config
├── .vercelignore                          # Excludes non-deploy files for fast uploads
├── .gitignore                             # Git ignore rules
├── Virat Kohli Score DashBoard.pbix       # Original Power BI dashboard
├── Virat Kohli Score DashBoard.pdf        # Power BI PDF export
├── LICENSE
└── README.md
```

---

## How to Run Locally

```bash
# 1. Install dependencies (if needed)
pip3 install -r requirements.txt

# 2. (Optional) Rebuild extended 2008–2026 CSV
python3 generate_mock_data.py

# 3. Run the full analysis, charts, round favicons, and live dashboard
/usr/bin/python3 analysis.py

# 4. Run and open the live dashboard directly in your browser
/usr/bin/python3 analysis.py --open
```

*(On macOS where default `python3` points to Python 3.15 without packages, use `/usr/bin/python3`, which has `pandas`, `numpy`, `matplotlib`, `seaborn`, `Pillow`, and `cv2` installed. OpenCV is optional — `analysis.py` gracefully falls back to a Pillow round crop if OpenCV is absent.)*

---

## Deploy to Vercel

This repo is preconfigured with [`vercel.json`](vercel.json) and [`.vercelignore`](.vercelignore) to serve `output/` as a fast static site with zero build step:

- **Option 1 — GitHub (recommended):**
  1. Push this project to a GitHub repository.
  2. Visit [vercel.com/new](https://vercel.com/new) and import the repository.
  3. Click **Deploy** — Vercel automatically detects `vercel.json` (`outputDirectory: "output"`, `cleanUrls: true`, rewrites for `/dashboard` → `/index.html`, and immutable asset caching).
- **Option 2 — Vercel CLI:**
  ```bash
  npx vercel --prod
  ```

> Whenever you update the CSV data, re-run `/usr/bin/python3 analysis.py` before deploying so `output/index.html`, `output/dashboard.html`, favicons, and all 12 charts stay in sync.

---

## Technologies Used

- **Python 3** — Data validation, analysis & HTML generator
- **Pandas & NumPy** — Data cleaning, integrity checks & aggregations
- **Matplotlib & Seaborn** — 12 publication-quality statistical charts
- **Pillow & OpenCV** — Portrait cropping, GrabCut background removal & round favicon generation
- **HTML / CSS / JS (Vanilla)** — Self-contained, responsive real-time dashboard
- **Vercel** — Static hosting & CDN deployment
- **Power BI** — Original dashboard (`.pbix` / `.pdf`)

---

## License

This project is licensed under the GNU General Public License v3.0 — see [LICENSE](LICENSE) for details.
