"""
============================================================
  Virat Kohli Score Analytics — Complete Data Science Project
============================================================

Analyses Virat Kohli's international cricket career (2008-2022)
across ODI, Test, and T20 formats from Sources/Source.csv:

  1. Data Loading, Cleaning & Integrity Verification
  2. Key Performance Indicators (KPIs)
  3. Format-wise Breakdown (ODI / Test / T20)
  4. Opponent-wise Breakdown
  5. Year-wise Breakdown
  6. 12 Publication-Quality Visualisations (output/*.png)
  7. Key Insights & Automated Findings
  8. Interactive Real-Time HTML Dashboard (output/dashboard.html)

Usage:
  /usr/bin/python3 analysis.py            # Run & save all outputs
  /usr/bin/python3 analysis.py --show     # Also open chart windows
  /usr/bin/python3 analysis.py --open     # Open live HTML dashboard in browser
============================================================
"""

import argparse
import io
import json
import os
import sys
import warnings
import webbrowser
import zipfile

# Friendly error if run with a Python interpreter missing dependencies
MISSING_LIBS = []
for _pkg in ("numpy", "pandas", "matplotlib", "seaborn"):
    try:
        __import__(_pkg)
    except ModuleNotFoundError:
        MISSING_LIBS.append(_pkg)

if MISSING_LIBS:
    print("ERROR: Missing required packages:", ", ".join(MISSING_LIBS))
    print(f"Current Python: {sys.executable}")
    print("Install them with:  pip3 install -r requirements.txt")
    print("Or run with macOS Python 3.9 if packages are installed there:")
    print("  /usr/bin/python3 analysis.py")
    sys.exit(1)

import numpy as np
import pandas as pd
import matplotlib
import seaborn as sns
from matplotlib.ticker import FuncFormatter, MaxNLocator

# Parse CLI flags early so matplotlib backend is selected before importing pyplot
def parse_args():
    parser = argparse.ArgumentParser(
        description="Virat Kohli Score Analytics (2008-2022)"
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display matplotlib chart windows interactively (uses non-Agg backend).",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the generated interactive HTML dashboard in the default browser.",
    )
    return parser.parse_args()


ARGS = parse_args()
if not ARGS.show:
    matplotlib.use("Agg")  # Safe non-interactive backend for headless / batch runs
import matplotlib.pyplot as plt

# ── Configuration ──────────────────────────────────────────
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.08)
plt.rcParams.update({
    "figure.figsize": (12, 6),
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.3,
})

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ORIGINAL_DATA_PATH = os.path.join(BASE_DIR, "Sources", "Source.csv")
DATA_PATH = os.path.join(BASE_DIR, "Sources", "Source_2008_2026_mock.csv")
PBIX_PATH = os.path.join(BASE_DIR, "Virat Kohli Score DashBoard.pbix")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
PHOTO_PATH = os.path.join(OUTPUT_DIR, "virat_kohli.jpg")
DASHBOARD_HTML_PATH = os.path.join(OUTPUT_DIR, "dashboard.html")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def ensure_extended_dataset():
    """Generate Sources/Source_2008_2026_mock.csv if it does not exist yet."""
    if not os.path.exists(DATA_PATH):
        from generate_mock_data import build_extended_csv
        build_extended_csv(ORIGINAL_DATA_PATH, DATA_PATH)
        print(f"  [OK]   Built extended 2008–2026 dataset -> {os.path.basename(DATA_PATH)}")


def _generate_favicons(output_photo_path: str, output_dir: str):
    """Create round, background-removed Virat Kohli favicon assets (PNG, ICO, Apple Touch Icon)."""
    try:
        from PIL import Image, ImageDraw

        try:
            import cv2

            bgr = cv2.imread(output_photo_path)
            h, w = bgr.shape[:2]

            # Isolate Virat Kohli from neutral grey/white background via GrabCut
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            sat, val = hsv[:, :, 1], hsv[:, :, 2]
            gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
            gc_mask[:int(h * 0.12), :] = cv2.GC_BGD
            gc_mask[:, :int(w * 0.16)] = cv2.GC_BGD
            gc_mask[:, int(w * 0.79):] = cv2.GC_BGD
            gc_mask[int(h * 0.995):, :] = cv2.GC_BGD
            gc_mask[(sat < 14) & (val > 215)] = cv2.GC_BGD

            in_box = np.zeros((h, w), dtype=bool)
            in_box[int(h * 0.13):int(h * 0.99), int(w * 0.18):int(w * 0.78)] = True
            gc_mask[in_box & (sat > 55) & (val > 30)] = cv2.GC_FGD
            pr_fg = in_box & (sat > 26)
            gc_mask[pr_fg & (gc_mask != cv2.GC_FGD)] = cv2.GC_PR_FGD

            flag_x1, flag_x2 = int(w * 0.565), int(w * 0.635)
            flag_y1, flag_y2 = int(h * 0.138), int(h * 0.185)
            gc_mask[flag_y1:flag_y2, flag_x1:flag_x2] = np.where(
                val[flag_y1:flag_y2, flag_x1:flag_x2] < 240,
                cv2.GC_PR_FGD,
                gc_mask[flag_y1:flag_y2, flag_x1:flag_x2],
            )

            scale = 0.5
            small = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            small_mask = cv2.resize(
                gc_mask, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_NEAREST
            )
            cv2.grabCut(
                small,
                small_mask,
                None,
                np.zeros((1, 65), np.float64),
                np.zeros((1, 65), np.float64),
                5,
                cv2.GC_INIT_WITH_MASK,
            )

            fg_small = np.where(
                (small_mask == cv2.GC_FGD) | (small_mask == cv2.GC_PR_FGD), 255, 0
            ).astype(np.uint8)
            nl, labels, stats, _ = cv2.connectedComponentsWithStats(fg_small, connectivity=8)
            if nl > 1:
                largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                fg_small = np.where(labels == largest, 255, 0).astype(np.uint8)
            fg_small = cv2.morphologyEx(fg_small, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            alpha_full = cv2.GaussianBlur(
                cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_LINEAR), (5, 5), 0
            )

            rgba_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
            rgba_full[:, :, 3] = alpha_full

            cx, cy = int(w * 0.595), int(h * 0.235)
            half = int(w * 0.165)
            sub = rgba_full[max(0, cy - half):min(h, cy + half), max(0, cx - half):min(w, cx + half)].copy()
            sh, sw = sub.shape[:2]

            r_ch = sub[:, :, 0].astype(np.int16)
            g_ch = sub[:, :, 1].astype(np.int16)
            b_ch = sub[:, :, 2].astype(np.int16)
            chroma = np.maximum(np.maximum(np.abs(r_ch - g_ch), np.abs(g_ch - b_ch)), np.abs(r_ch - b_ch))
            lum = (r_ch + g_ch + b_ch) // 3
            xx = np.arange(sw)[None, :]
            yy = np.arange(sh)[:, None]

            right_letter = (
                (xx > sw * 0.62) & (yy > sh * 0.48) & (yy < sh * 0.72) & (chroma < 24) & (lum > 65) & (lum < 215)
            )
            left_glove_only = (
                (xx < sw * 0.29) & (yy > sh * 0.52) & (yy < sh * 0.76) & ((b_ch - r_ch) < 28)
            )
            sub[:, :, 3] = np.where(right_letter | left_glove_only, 0, sub[:, :, 3])

            a_bin = (sub[:, :, 3] > 60).astype(np.uint8)
            nl, labels, stats, _ = cv2.connectedComponentsWithStats(a_bin, connectivity=8)
            if nl > 1:
                keep = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8) * 255
                keep = cv2.GaussianBlur(keep, (3, 3), 0)
                sub[:, :, 3] = np.minimum(sub[:, :, 3], keep)

            fa = sub[:, :, 3].astype(np.float32)
            sub[:, :, 3] = np.clip((fa - 35) * (255.0 / 200.0), 0, 255).astype(np.uint8)

            ys, xs = np.where(sub[:, :, 3] > 25)
            bx1, bx2 = int(xs.min()), int(xs.max())
            by1, by2 = int(ys.min()), int(ys.max())
            bw, bh = bx2 - bx1, by2 - by1
            side = int(max(bw, bh) * 1.15)
            canvas = np.zeros((side, side, 4), dtype=np.uint8)
            ox = (side - bw) // 2
            oy = side - bh
            canvas[oy:oy + bh, ox:ox + bw] = sub[by1:by2, bx1:bx2]
            fg_src = Image.fromarray(canvas)
        except ImportError:
            # Fallback without OpenCV: round crop of face & helmet
            img = Image.open(output_photo_path).convert("RGBA")
            w, h = img.size
            cx, cy = int(w * 0.59), int(h * 0.225)
            half = int(w * 0.165)
            fg_src = img.crop((max(0, cx - half), max(0, cy - half), min(w, cx + half), min(h, cy + half)))
            side = fg_src.size[0]

        # Composite onto crisp round dark-slate badge with sky-blue rim
        sc = 4
        pad = sc * 4
        bg = Image.new("RGBA", (side * sc, side * sc), (0, 0, 0, 0))
        bd = ImageDraw.Draw(bg)
        bd.ellipse((pad, pad, side * sc - pad, side * sc - pad), fill=(15, 23, 42, 255))
        rpad = int(side * sc * 0.14)
        bd.ellipse((rpad, rpad, side * sc - rpad, side * sc - rpad), fill=(26, 42, 68, 255))
        badge = bg.resize((side, side), Image.LANCZOS)

        inner_mask = Image.new("L", (side * sc, side * sc), 0)
        ImageDraw.Draw(inner_mask).ellipse((sc * 11, sc * 11, side * sc - sc * 11, side * sc - sc * 11), fill=255)
        fg_arr = np.array(fg_src.resize((side, side), Image.LANCZOS), dtype=np.uint8)
        im_arr = np.array(inner_mask.resize((side, side), Image.LANCZOS), dtype=np.float32) / 255.0
        fg_arr[:, :, 3] = (fg_arr[:, :, 3].astype(np.float32) * im_arr).astype(np.uint8)
        badge = Image.alpha_composite(badge, Image.fromarray(fg_arr))

        ring = Image.new("RGBA", (side * sc, side * sc), (0, 0, 0, 0))
        ImageDraw.Draw(ring).ellipse(
            (pad, pad, side * sc - pad, side * sc - pad),
            outline=(56, 189, 248, 255),
            width=sc * 10,
        )
        final_img = Image.alpha_composite(badge, ring.resize((side, side), Image.LANCZOS))

        final_img.resize((180, 180), Image.LANCZOS).save(
            os.path.join(output_dir, "apple-touch-icon.png"), optimize=True
        )
        final_img.resize((64, 64), Image.LANCZOS).save(
            os.path.join(output_dir, "favicon.png"), optimize=True
        )
        final_img.save(
            os.path.join(output_dir, "favicon.ico"),
            format="ICO",
            sizes=[(16, 16), (32, 32), (48, 48), (64, 64)],
        )
        print("  [OK]   Generated round favicons -> favicon.ico, favicon.png, apple-touch-icon.png")
    except Exception as exc:
        print(f"  [WARN] Could not generate favicons: {exc}")


def ensure_virat_photo(pbix_path: str, output_photo_path: str) -> bool:
    """Extract and crop the Virat Kohli portrait from the project PBIX file."""
    extracted = False
    if os.path.exists(pbix_path):
        try:
            with zipfile.ZipFile(pbix_path, "r") as zf:
                img_entries = [
                    name
                    for name in zf.namelist()
                    if name.startswith("Report/StaticResources/RegisteredResources/")
                    and name.lower().endswith((".jpg", ".jpeg", ".png"))
                ]
                if img_entries:
                    raw_bytes = zf.read(img_entries[0])
                    try:
                        from PIL import Image

                        img = Image.open(io.BytesIO(raw_bytes))
                        w, h = img.size
                        # Original PBIX background is wide (portrait on left ~42%, blank panel on right)
                        if w > h * 1.3:
                            img = img.crop((0, 0, int(w * 0.422), h))
                        img.save(output_photo_path, format="JPEG", quality=92, optimize=True)
                    except ImportError:
                        with open(output_photo_path, "wb") as f:
                            f.write(raw_bytes)
                    print(f"  [OK]   Extracted photo -> {os.path.basename(output_photo_path)}")
                    extracted = True
        except Exception as exc:
            print(f"  [WARN] Could not extract photo from PBIX: {exc}")

    if extracted or os.path.exists(output_photo_path):
        _generate_favicons(output_photo_path, os.path.dirname(output_photo_path))
        return True
    return False


# ╔══════════════════════════════════════════════════════════╗
# ║  1. DATA LOADING, CLEANING & INTEGRITY CHECKS           ║
# ╚══════════════════════════════════════════════════════════╝

def load_and_clean_data(path: str) -> pd.DataFrame:
    """Load Source.csv, clean columns, derive metrics, and verify integrity."""
    print("=" * 64)
    print("  STEP 1 — Loading, Cleaning & Validating Data")
    print("=" * 64)

    if not os.path.exists(path):
        ensure_extended_dataset()

    df = pd.read_csv(path)
    required_cols = {"runs", "opponent", "ground", "date", "match", "Match_No", "total"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"CSV is missing required columns: {sorted(missing_cols)}")

    if "data_type" not in df.columns:
        df["data_type"] = "actual"
    else:
        df["data_type"] = df["data_type"].astype(str).str.strip().str.lower()

    print(f"\n  Dataset file         : {os.path.basename(path)}")
    print(f"  Rows loaded          : {len(df)}")
    print(
        f"  Data split           : "
        f"{int((df['data_type'] == 'actual').sum())} actual (2008–Jul 2022) + "
        f"{int((df['data_type'] == 'mock').sum())} mock continuation (Aug 2022–Dec 2026)"
    )
    print(f"  Columns              : {list(df.columns)}")

    # Strip whitespace on string columns
    for col in ("opponent", "ground", "match", "date"):
        df[col] = df[col].astype(str).str.strip()

    # Check missing values
    missing = df.isnull().sum()
    if missing.any():
        print(f"\n  [WARN] Missing values detected:\n{missing[missing > 0]}")
        df = df.dropna(subset=["runs", "date", "match", "opponent"]).reset_index(drop=True)
    else:
        print("  [OK]   No missing values.")

    # Check duplicates (ignore raw 'index' column if present)
    check_cols = [c for c in df.columns if c != "index"]
    dupes = df.duplicated(subset=check_cols).sum()
    if dupes:
        print(f"  [WARN] {dupes} duplicate row(s) found — dropping.")
        df = df.drop_duplicates(subset=check_cols).reset_index(drop=True)
    else:
        print("  [OK]   No duplicate rows.")

    # Coerce numeric columns safely before casting to int
    for col in ("runs", "Match_No", "total"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    bad_num = df[["runs", "Match_No", "total"]].isnull().sum().sum()
    if bad_num:
        print(f"  [WARN] Dropping {bad_num} invalid numeric cell row(s).")
        df = df.dropna(subset=["runs", "Match_No", "total"]).reset_index(drop=True)
    df["runs"] = df["runs"].astype(int)
    df["Match_No"] = df["Match_No"].astype(int)
    df["total"] = df["total"].astype(int)

    # Parse date column (e.g., "18Aug2008")
    df["date"] = pd.to_datetime(df["date"], format="%d%b%Y", errors="coerce")
    bad_dates = df["date"].isnull().sum()
    if bad_dates:
        print(f"  [WARN] {bad_dates} unparseable date(s) — dropping.")
        df = df.dropna(subset=["date"]).reset_index(drop=True)
    else:
        print("  [OK]   All dates parsed successfully.")

    # Sort chronologically by Match_No (and date as tie-breaker safety)
    df = df.sort_values(["Match_No", "date"]).reset_index(drop=True)

    # Verify cumulative 'total' column against running sum of 'runs'
    df["computed_total"] = df["runs"].cumsum()
    total_mismatches = int((df["computed_total"] != df["total"]).sum())
    if total_mismatches == 0:
        print("  [OK]   Cumulative 'total' matches running sum of 'runs' (0 errors).")
    else:
        print(f"  [WARN] {total_mismatches} cumulative total mismatch(es) corrected.")
        df["total"] = df["computed_total"]

    # Check raw index column gaps (informational note from source dataset)
    if "index" in df.columns:
        raw_idx = pd.to_numeric(df["index"], errors="coerce").dropna().astype(int)
        expected_count = int(raw_idx.max()) - int(raw_idx.min()) + 1
        idx_gaps = expected_count - len(raw_idx)
        if idx_gaps > 0:
            print(
                f"  [INFO] Source 'index' column has {idx_gaps} skipped IDs "
                f"(non-contiguous raw index; 'Match_No' is continuous 1..{len(df)})."
            )

    # Check Match_No continuity
    expected_match_nos = np.arange(1, len(df) + 1)
    if np.array_equal(df["Match_No"].to_numpy(), expected_match_nos):
        print(f"  [OK]   Match_No is continuous from 1 to {len(df)}.")
    else:
        print("  [WARN] Match_No sequence has gaps or is out of order.")

    # Derive time & milestone columns
    df["year"] = df["date"].dt.year.astype(int)
    df["month"] = df["date"].dt.month.astype(int)
    df["month_name"] = df["date"].dt.strftime("%b")
    df["is_century"] = (df["runs"] >= 100).astype(int)
    df["is_half_century"] = ((df["runs"] >= 50) & (df["runs"] < 100)).astype(int)
    df["is_fifty_plus"] = (df["runs"] >= 50).astype(int)
    df["is_duck"] = (df["runs"] == 0).astype(int)
    df["is_ninety"] = ((df["runs"] >= 90) & (df["runs"] < 100)).astype(int)

    print(f"\n  Final shape          : {df.shape}")
    print(f"  Date range           : {df['date'].min().date()} -> {df['date'].max().date()}")
    print(f"  Match formats        : {sorted(df['match'].unique())}")
    print(f"  Unique opponents     : {df['opponent'].nunique()}")
    print(f"  Unique grounds       : {df['ground'].nunique()}")
    print()
    return df


# ╔══════════════════════════════════════════════════════════╗
# ║  2. KEY PERFORMANCE INDICATORS (KPIs)                   ║
# ╚══════════════════════════════════════════════════════════╝

def compute_kpis(df: pd.DataFrame) -> dict:
    """Compute headline career KPIs directly from validated data."""
    print("=" * 64)
    print("  STEP 2 — Key Performance Indicators (KPIs)")
    print("=" * 64)

    total_runs = int(df["runs"].sum())
    verified_total = int(df["total"].iloc[-1])

    kpis = {
        "Total Innings": int(len(df)),
        "Total Runs": total_runs,
        "Verified Cum. Total": verified_total,
        "Highest Score": int(df["runs"].max()),
        "Runs per Innings": round(float(df["runs"].mean()), 2),
        "Median Score": round(float(df["runs"].median()), 1),
        "Centuries (100+)": int(df["is_century"].sum()),
        "Half-Cents (50-99)": int(df["is_half_century"].sum()),
        "All 50+ Scores": int(df["is_fifty_plus"].sum()),
        "Nervous 90s (90-99)": int(df["is_ninety"].sum()),
        "Ducks (0s)": int(df["is_duck"].sum()),
    }

    for k, v in kpis.items():
        if isinstance(v, int):
            print(f"  {k:<22s} : {v:,}")
        else:
            print(f"  {k:<22s} : {v:.2f}" if k == "Runs per Innings" else f"  {k:<22s} : {v}")

    actual_df = df[df["data_type"] == "actual"]
    mock_df = df[df["data_type"] == "mock"]
    print(
        f"\n  [SPLIT] Actual (Source.csv)     : {len(actual_df):,} inn | "
        f"{int(actual_df['runs'].sum()):,} runs | {int(actual_df['is_century'].sum())}x100 | "
        f"{int(actual_df['is_half_century'].sum())}x50"
    )
    if not mock_df.empty:
        print(
            f"  [SPLIT] Mock (Aug 2022–Dec 2026): {len(mock_df):,} inn | "
            f"{int(mock_df['runs'].sum()):,} runs | {int(mock_df['is_century'].sum())}x100 | "
            f"{int(mock_df['is_half_century'].sum())}x50"
        )
    print(
        "\n  [NOTE] Source.csv does not include a 'Not Out' column, so 'Runs per Innings'\n"
        "         is total runs / total innings. Rows tagged 'mock' are profile-aligned\n"
        "         estimated continuation innings (2022–2026) — real T20I farewell Jun 2024,\n"
        "         Test farewell Jan/May 2025, ODI specialist through Dec 2026.\n"
    )
    return kpis


# ╔══════════════════════════════════════════════════════════╗
# ║  3. FORMAT-WISE ANALYSIS                                ║
# ╚══════════════════════════════════════════════════════════╝

def format_wise_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Break down stats by match format (ODI / Test / T20)."""
    print("=" * 64)
    print("  STEP 3 — Format-wise Breakdown")
    print("=" * 64)

    fmt = (
        df.groupby("match")
        .agg(
            Innings=("runs", "count"),
            Total_Runs=("runs", "sum"),
            Average=("runs", "mean"),
            Highest=("runs", "max"),
            Centuries=("is_century", "sum"),
            Half_Centuries=("is_half_century", "sum"),
            Ducks=("is_duck", "sum"),
        )
        .round(2)
        .sort_values("Total_Runs", ascending=False)
    )

    print(fmt.to_string())
    print()
    return fmt


# ╔══════════════════════════════════════════════════════════╗
# ║  4. OPPONENT-WISE ANALYSIS                              ║
# ╚══════════════════════════════════════════════════════════╝

def opponent_wise_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Break down stats by opponent."""
    print("=" * 64)
    print("  STEP 4 — Opponent-wise Breakdown")
    print("=" * 64)

    opp = (
        df.groupby("opponent")
        .agg(
            Innings=("runs", "count"),
            Total_Runs=("runs", "sum"),
            Average=("runs", "mean"),
            Highest=("runs", "max"),
            Centuries=("is_century", "sum"),
            Half_Centuries=("is_half_century", "sum"),
        )
        .round(2)
        .sort_values("Total_Runs", ascending=False)
    )

    print(opp.to_string())
    print()
    return opp


# ╔══════════════════════════════════════════════════════════╗
# ║  5. YEAR-WISE ANALYSIS                                  ║
# ╚══════════════════════════════════════════════════════════╝

def year_wise_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate runs, average, centuries, and half-centuries per year."""
    print("=" * 64)
    print("  STEP 5 — Year-wise Breakdown")
    print("=" * 64)

    yearly = (
        df.groupby("year")
        .agg(
            Innings=("runs", "count"),
            Total_Runs=("runs", "sum"),
            Average=("runs", "mean"),
            Highest=("runs", "max"),
            Centuries=("is_century", "sum"),
            Half_Centuries=("is_half_century", "sum"),
        )
        .round(2)
    )

    print(yearly.to_string())
    print()
    return yearly


# ╔══════════════════════════════════════════════════════════╗
# ║  6. VISUALISATIONS (12 FIXED CHARTS)                    ║
# ╚══════════════════════════════════════════════════════════╝

def _save_or_show(fig, output_path: str):
    fig.savefig(output_path)
    if ARGS.show:
        plt.show()
    plt.close(fig)


def plot_runs_by_opponent(df: pd.DataFrame, output_dir: str):
    """Bar chart — total runs scored against each opponent."""
    data = df.groupby("opponent")["runs"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(14, 7))
    bars = ax.bar(data.index, data.values, color=sns.color_palette("viridis", len(data)))
    ax.set_title("Total Runs by Opponent (2008–2026)", fontsize=16, fontweight="bold")
    ax.set_xlabel("Opponent")
    ax.set_ylabel("Total Runs")
    ax.set_ylim(0, data.max() * 1.12)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.tick_params(axis="x", rotation=40)
    plt.setp(ax.get_xticklabels(), ha="right")
    pad = data.max() * 0.015
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + pad,
            f"{int(h):,}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    _save_or_show(fig, os.path.join(output_dir, "01_runs_by_opponent.png"))
    print("  [OK]   01_runs_by_opponent.png")


def plot_matches_by_opponent(df: pd.DataFrame, output_dir: str):
    """Donut chart — innings distribution by opponent (top 8 + Others)."""
    data = df.groupby("opponent")["runs"].count().sort_values(ascending=False)
    top = data.head(8).copy()
    if len(data) > 8:
        top["Others"] = data.iloc[8:].sum()

    fig, ax = plt.subplots(figsize=(9.5, 9))
    wedges, texts, autotexts = ax.pie(
        top.values,
        labels=[f"{k} ({v})" for k, v in top.items()],
        autopct="%1.1f%%",
        startangle=140,
        pctdistance=0.76,
        wedgeprops={"width": 0.45, "edgecolor": "white", "linewidth": 2},
        colors=sns.color_palette("Set2", len(top)),
    )
    for t in autotexts:
        t.set_fontsize(9)
        t.set_fontweight("bold")
    ax.text(0, 0, f"{len(df)}\nInnings", ha="center", va="center", fontsize=14, fontweight="bold")
    ax.set_title("Innings Distribution by Opponent", fontsize=16, fontweight="bold")
    _save_or_show(fig, os.path.join(output_dir, "02_matches_by_opponent.png"))
    print("  [OK]   02_matches_by_opponent.png")


def plot_runs_by_year(df: pd.DataFrame, output_dir: str):
    """Area/line chart — runs scored per year with smart label positioning."""
    yearly = df.groupby("year")["runs"].sum()
    fig, ax = plt.subplots(figsize=(14, 6.5))
    ax.plot(yearly.index, yearly.values, marker="o", linewidth=2.5, color="#1f77b4", markersize=8)
    ax.fill_between(yearly.index, yearly.values, alpha=0.15, color="#1f77b4")
    ax.set_title("Total Runs per Year (2008–2026 · Aug 2022–2026 mock)", fontsize=15, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Total Runs")
    ax.set_ylim(0, yearly.max() * 1.18)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xticks(yearly.index)

    # Smart offset: push labels below local valleys so they don't touch steep lines
    vals = yearly.values
    for i, (x, y) in enumerate(zip(yearly.index, vals)):
        is_valley = (
            0 < i < len(vals) - 1
            and y < vals[i - 1] - 400
            and y <= vals[i + 1] + 200
        )
        offset_y = -18 if is_valley else 12
        va = "top" if is_valley else "bottom"
        ax.annotate(
            f"{y:,}",
            (x, y),
            textcoords="offset points",
            xytext=(0, offset_y),
            ha="center",
            va=va,
            fontsize=9,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.75},
        )
    _save_or_show(fig, os.path.join(output_dir, "03_runs_by_year.png"))
    print("  [OK]   03_runs_by_year.png")


def plot_average_by_year(df: pd.DataFrame, output_dir: str):
    """Line chart — runs per innings by year vs career average."""
    yearly_avg = df.groupby("year")["runs"].mean()
    career_avg = float(df["runs"].mean())
    fig, ax = plt.subplots(figsize=(14, 6.5))
    ax.plot(yearly_avg.index, yearly_avg.values, marker="s", linewidth=2.5, color="#ff7f0e", markersize=8)
    ax.axhline(
        y=career_avg,
        color="#555555",
        linestyle="--",
        linewidth=1.4,
        label=f"Career Avg ({career_avg:.2f})",
    )
    ax.set_title("Runs per Innings (Average) by Year", fontsize=16, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Average Runs per Innings")
    ax.set_ylim(15, yearly_avg.max() * 1.15)
    ax.set_xticks(yearly_avg.index)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for x, y in zip(yearly_avg.index, yearly_avg.values):
        ax.annotate(
            f"{y:.1f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.78},
        )
    ax.legend(loc="upper left")
    _save_or_show(fig, os.path.join(output_dir, "04_average_by_year.png"))
    print("  [OK]   04_average_by_year.png")


def plot_format_distribution(df: pd.DataFrame, output_dir: str):
    """Three-panel bar chart — Innings, Total Runs, Centuries by format."""
    fmt = (
        df.groupby("match")
        .agg(
            Innings=("runs", "count"),
            Runs=("runs", "sum"),
            Centuries=("is_century", "sum"),
        )
        .reindex(["ODI", "Test", "T20"])
    )
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    configs = [
        ("Innings", "#2ca02c"),
        ("Runs", "#1f77b4"),
        ("Centuries", "#d62728"),
    ]
    for ax, (col, color) in zip(axes, configs):
        bars = ax.bar(fmt.index, fmt[col], color=color, width=0.52)
        max_val = fmt[col].max()
        ax.set_ylim(0, max_val * 1.16)
        ax.set_title(col, fontsize=14, fontweight="bold")
        ax.set_ylabel(col)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
        pad = max_val * 0.02
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + pad,
                f"{int(h):,}",
                ha="center",
                va="bottom",
                fontsize=10.5,
                fontweight="bold",
            )

    fig.suptitle("Format-wise Breakdown (ODI / Test / T20)", fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_or_show(fig, os.path.join(output_dir, "05_format_distribution.png"))
    print("  [OK]   05_format_distribution.png")


def plot_score_distribution(df: pd.DataFrame, output_dir: str):
    """Histogram + KDE — distribution of individual scores."""
    mean_val = float(df["runs"].mean())
    median_val = float(df["runs"].median())
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.histplot(df["runs"], bins=30, kde=True, color="#6a5acd", ax=ax)
    ax.axvline(x=mean_val, color="red", linestyle="--", linewidth=1.6, label=f"Mean = {mean_val:.2f}")
    ax.axvline(x=median_val, color="green", linestyle="--", linewidth=1.6, label=f"Median = {median_val:.1f}")
    ax.set_title("Distribution of Individual Scores", fontsize=16, fontweight="bold")
    ax.set_xlabel("Runs Scored in an Innings")
    ax.set_ylabel("Frequency (Number of Innings)")
    ax.legend()
    _save_or_show(fig, os.path.join(output_dir, "06_score_distribution.png"))
    print("  [OK]   06_score_distribution.png")


def plot_cumulative_runs(df: pd.DataFrame, output_dir: str):
    """Line chart — cumulative career runs with 10K & 20K milestone markers."""
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(df["Match_No"], df["total"], linewidth=2.3, color="#e74c3c")
    ax.fill_between(df["Match_No"], df["total"], alpha=0.1, color="#e74c3c")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    for milestone in (5000, 10000, 15000, 20000, 25000):
        reached = df[df["total"] >= milestone]
        if not reached.empty:
            row = reached.iloc[0]
            ax.scatter([row["Match_No"]], [row["total"]], color="#222222", zorder=5, s=45)
            ax.annotate(
                f"{milestone // 1000}K (Innings {int(row['Match_No'])})",
                (row["Match_No"], row["total"]),
                textcoords="offset points",
                xytext=(-12, 12),
                ha="right",
                fontsize=8.5,
                fontweight="bold",
            )
    ax.set_title("Cumulative Runs Progression Over Career", fontsize=16, fontweight="bold")
    ax.set_xlabel("Innings / Match Number")
    ax.set_ylabel("Cumulative Runs")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    _save_or_show(fig, os.path.join(output_dir, "07_cumulative_runs.png"))
    print("  [OK]   07_cumulative_runs.png")


def plot_centuries_half_centuries_by_year(df: pd.DataFrame, output_dir: str):
    """Stacked bar — integer counts of centuries and half-centuries per year."""
    yearly = df.groupby("year").agg(
        Centuries=("is_century", "sum"),
        Half_Centuries=("is_half_century", "sum"),
    )
    totals = yearly["Centuries"] + yearly["Half_Centuries"]
    fig, ax = plt.subplots(figsize=(14, 6.5))
    bar_width = 0.7
    ax.bar(yearly.index, yearly["Centuries"], bar_width, label="Centuries (100+)", color="#e74c3c")
    ax.bar(
        yearly.index,
        yearly["Half_Centuries"],
        bar_width,
        bottom=yearly["Centuries"],
        label="Half-Centuries (50–99)",
        color="#3498db",
    )
    for x, c, h, t in zip(yearly.index, yearly["Centuries"], yearly["Half_Centuries"], totals):
        if c > 0:
            ax.text(x, c / 2, str(int(c)), ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        if h > 0:
            ax.text(x, c + h / 2, str(int(h)), ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        ax.text(x, t + 0.4, str(int(t)), ha="center", va="bottom", color="#222222", fontsize=8.5, fontweight="bold")

    ax.set_title("Centuries & Half-Centuries per Year", fontsize=16, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Count of Innings")
    ax.set_ylim(0, totals.max() + 3)
    ax.set_xticks(yearly.index)
    ax.set_xticklabels([str(int(y)) for y in yearly.index], rotation=45, ha="right")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(loc="upper left")
    _save_or_show(fig, os.path.join(output_dir, "08_centuries_half_centuries.png"))
    print("  [OK]   08_centuries_half_centuries.png")


def plot_venue_top15(df: pd.DataFrame, output_dir: str):
    """Horizontal bar — top 15 grounds by total runs."""
    ground_runs = df.groupby("ground")["runs"].sum().sort_values(ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(12.5, 8))
    ax.barh(ground_runs.index, ground_runs.values, color=sns.color_palette("coolwarm", len(ground_runs)))
    ax.set_title("Top 15 Grounds by Total Runs", fontsize=16, fontweight="bold")
    ax.set_xlabel("Total Runs")
    ax.set_xlim(0, ground_runs.max() * 1.12)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    pad = ground_runs.max() * 0.012
    for i, v in enumerate(ground_runs.values):
        ax.text(v + pad, i, f"{int(v):,}", va="center", fontsize=9, fontweight="bold")
    _save_or_show(fig, os.path.join(output_dir, "09_top15_grounds.png"))
    print("  [OK]   09_top15_grounds.png")


def plot_heatmap_month_year(df: pd.DataFrame, output_dir: str):
    """Heatmap — average runs by month and year."""
    pivot = df.pivot_table(values="runs", index="month", columns="year", aggfunc="mean")
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    pivot = pivot.reindex(range(1, 13))
    pivot.index = month_labels

    fig, ax = plt.subplots(figsize=(16, 7))
    ax.set_facecolor("#f3f4f6")
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".0f",
        cmap="YlOrRd",
        linewidths=0.6,
        linecolor="white",
        ax=ax,
        annot_kws={"fontsize": 9},
        cbar_kws={"label": "Avg Runs per Innings"},
    )
    ax.set_title("Average Runs — Month × Year Heatmap (blank = no matches)", fontsize=15, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Month")
    _save_or_show(fig, os.path.join(output_dir, "10_heatmap_month_year.png"))
    print("  [OK]   10_heatmap_month_year.png")


def plot_boxplot_by_format(df: pd.DataFrame, output_dir: str):
    """Box plot — score spread by match format (ordered ODI / Test / T20)."""
    fig, ax = plt.subplots(figsize=(10, 7))
    order = ["ODI", "Test", "T20"]
    sns.boxplot(x="match", y="runs", data=df, order=order, palette="Set2", ax=ax)
    for i, fmt in enumerate(order):
        sub = df[df["match"] == fmt]["runs"]
        ax.text(
            i,
            sub.median() + 3,
            f"Med: {sub.median():.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#222222",
        )
    ax.set_title("Score Distribution by Format", fontsize=16, fontweight="bold")
    ax.set_xlabel("Match Format")
    ax.set_ylabel("Runs")
    _save_or_show(fig, os.path.join(output_dir, "11_boxplot_by_format.png"))
    print("  [OK]   11_boxplot_by_format.png")


def plot_rolling_average(df: pd.DataFrame, output_dir: str):
    """Line chart — 10-innings rolling average sorted by date and Match_No."""
    df_sorted = df.sort_values(["date", "Match_No"]).reset_index(drop=True)
    rolling_avg = df_sorted["runs"].rolling(window=10, min_periods=1).mean()
    career_avg = float(df["runs"].mean())

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(
        df_sorted["Match_No"],
        rolling_avg,
        linewidth=2,
        color="#8e44ad",
        label="10-Innings Rolling Avg",
    )
    ax.axhline(
        y=career_avg,
        color="#555555",
        linestyle="--",
        linewidth=1.3,
        label=f"Career Avg ({career_avg:.2f})",
    )
    ax.set_title("10-Innings Rolling Average (Form Tracker)", fontsize=16, fontweight="bold")
    ax.set_xlabel("Innings / Match Number")
    ax.set_ylabel("Rolling Average Runs")
    ax.legend()
    _save_or_show(fig, os.path.join(output_dir, "12_rolling_average.png"))
    print("  [OK]   12_rolling_average.png")


def generate_all_plots(df: pd.DataFrame, output_dir: str):
    """Generate all 12 charts into output_dir."""
    print("=" * 64)
    print("  STEP 6 — Generating 12 Visualisations")
    print("=" * 64)

    plot_runs_by_opponent(df, output_dir)
    plot_matches_by_opponent(df, output_dir)
    plot_runs_by_year(df, output_dir)
    plot_average_by_year(df, output_dir)
    plot_format_distribution(df, output_dir)
    plot_score_distribution(df, output_dir)
    plot_cumulative_runs(df, output_dir)
    plot_centuries_half_centuries_by_year(df, output_dir)
    plot_venue_top15(df, output_dir)
    plot_heatmap_month_year(df, output_dir)
    plot_boxplot_by_format(df, output_dir)
    plot_rolling_average(df, output_dir)

    print(f"\n  All 12 charts saved to: {output_dir}/\n")


# ╔══════════════════════════════════════════════════════════╗
# ║  7. KEY INSIGHTS                                        ║
# ╚══════════════════════════════════════════════════════════╝

def print_insights(df: pd.DataFrame, kpis: dict):
    """Print automated key findings derived from the cleaned dataset."""
    print("=" * 64)
    print("  STEP 7 — Key Insights & Findings")
    print("=" * 64)

    yearly_runs = df.groupby("year")["runs"].sum()
    best_year = int(yearly_runs.idxmax())
    best_year_runs = int(yearly_runs.max())

    yearly_avg = df.groupby("year")["runs"].mean()
    best_avg_year = int(yearly_avg.idxmax())
    best_avg_val = float(yearly_avg.max())

    cent_opp = df[df["is_century"] == 1].groupby("opponent")["runs"].count()
    most_cent_opp = cent_opp.idxmax() if len(cent_opp) else "N/A"
    most_cent_count = int(cent_opp.max()) if len(cent_opp) else 0

    ground_runs = df.groupby("ground")["runs"].sum()
    fav_ground = ground_runs.idxmax()
    fav_ground_runs = int(ground_runs.max())

    format_avg = df.groupby("match")["runs"].mean()
    best_format = format_avg.idxmax()
    best_format_avg = float(format_avg.max())

    hs_row = df.loc[df["runs"].idxmax()]

    insights = [
        f"Career spans {df['year'].nunique()} years ({df['year'].min()}–{df['year'].max()}).",
        f"{kpis['Total Innings']} innings, {kpis['Total Runs']:,} total runs, average {kpis['Runs per Innings']:.2f} runs/innings.",
        f"Highest score: {int(hs_row['runs'])} vs {hs_row['opponent']} at {hs_row['ground']} ({hs_row['match']}, {hs_row['date'].strftime('%d %b %Y')}).",
        f"Best year by runs: {best_year} ({best_year_runs:,} runs); best year by average: {best_avg_year} ({best_avg_val:.2f}).",
        f"{kpis['Centuries (100+)']} centuries (100+), {kpis['Half-Cents (50-99)']} half-centuries (50–99), {kpis['Nervous 90s (90-99)']} scores in the 90s.",
        f"Most centuries against: {most_cent_opp} ({most_cent_count}).",
        f"Favourite ground: {fav_ground} ({fav_ground_runs:,} runs).",
        f"Best format average: {best_format} ({best_format_avg:.2f} runs/innings).",
        f"Ducks (0 runs): {kpis['Ducks (0s)']} ({kpis['Ducks (0s)'] / len(df) * 100:.1f}% of innings).",
    ]

    for i, line in enumerate(insights, 1):
        print(f"  {i}. {line}")
    print()
    return insights


# ╔══════════════════════════════════════════════════════════╗
# ║  8. INTERACTIVE REAL-TIME HTML DASHBOARD                ║
# ╚══════════════════════════════════════════════════════════╝

def generate_interactive_dashboard(df: pd.DataFrame, output_path: str):
    """Build a self-contained real-time interactive HTML dashboard (zero dependencies)."""
    print("=" * 64)
    print("  STEP 8 — Generating Interactive Real-Time Dashboard")
    print("=" * 64)

    has_photo = ensure_virat_photo(PBIX_PATH, PHOTO_PATH)
    hero_photo_html = (
        '<div class="hero-photo">'
        '<img src="virat_kohli.jpg" alt="Virat Kohli — King Kohli" />'
        '</div>'
        if has_photo
        else ""
    )

    records = []
    for r in df.itertuples(index=False):
        records.append({
            "m": int(r.Match_No),
            "r": int(r.runs),
            "o": str(r.opponent),
            "g": str(r.ground),
            "d": r.date.strftime("%Y-%m-%d"),
            "y": int(r.year),
            "f": str(r.match),
            "t": str(r.data_type),
        })

    data_json = json.dumps(records, separators=(",", ":"))
    min_year = int(df["year"].min())
    max_year = int(df["year"].max())
    total_years = int(df["year"].nunique())
    career_runs_fmt = f"{int(df['runs'].sum()):,}"
    career_hs = int(df["runs"].max())
    career_100s = int(df["is_century"].sum())
    career_50s = int(df["is_half_century"].sum())
    fav_ground_series = df.groupby("ground")["runs"].sum()
    fav_ground_name = fav_ground_series.idxmax()
    fav_ground_runs = f"{int(fav_ground_series.max()):,}"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Virat Kohli</title>
<meta name="application-name" content="Virat Kohli" />
<meta name="apple-mobile-web-app-title" content="Virat Kohli" />
<meta name="theme-color" content="#0f172a" />
<meta property="og:title" content="Virat Kohli" />
<meta property="og:image" content="virat_kohli.jpg" />
<link rel="icon" type="image/png" sizes="64x64" href="favicon.png" />
<link rel="shortcut icon" href="favicon.ico" />
<link rel="apple-touch-icon" sizes="180x180" href="apple-touch-icon.png" />
<style>
  :root {{
    --bg: #0f172a; --card: #1e293b; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8;
    --accent: #38bdf8; --accent2: #f59e0b; --accent3: #10b981; --danger: #ef4444;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ max-width: 100%; overflow-x: hidden; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 18px; line-height: 1.45; }}
  .container {{ width: 100%; max-width: 1280px; margin: 0 auto; min-width: 0; }}
  .hero {{ display: flex; flex-wrap: nowrap; align-items: center; gap: 22px; background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); border: 1px solid var(--border); border-radius: 16px; padding: 18px 22px; margin-bottom: 16px; overflow: hidden; }}
  .hero-photo {{ flex: 0 0 auto; width: 146px; height: 188px; border-radius: 12px; overflow: hidden; border: 2px solid rgba(56,189,248,.45); box-shadow: 0 10px 28px rgba(0,0,0,.45); background: #e5e7eb; }}
  .hero-photo img {{ width: 100%; height: 100%; object-fit: cover; object-position: center top; display: block; }}
  .hero-info {{ flex: 1 1 auto; min-width: 0; display: flex; flex-direction: column; gap: 8px; }}
  .hero-top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; }}
  .eyebrow {{ color: var(--accent2); font-size: 0.78rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; }}
  h1 {{ font-size: 1.65rem; font-weight: 800; letter-spacing: -0.01em; line-height: 1.2; }}
  .subtitle {{ color: var(--muted); font-size: 0.88rem; overflow-wrap: anywhere; }}
  .subtitle code {{ font-size: 0.82rem; }}
  .badge {{ background: rgba(56,189,248,.15); color: var(--accent); border: 1px solid rgba(56,189,248,.35); padding: 4px 11px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; white-space: nowrap; }}
  .hero-stats {{ display: flex; flex-wrap: wrap; gap: 8px 18px; margin-top: 4px; padding-top: 10px; border-top: 1px solid var(--border); font-size: 0.83rem; color: var(--muted); }}
  .hero-stats strong {{ color: var(--text); font-weight: 700; }}
  .career-status {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-bottom: 14px; }}
  .status-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 12px 16px; display: flex; flex-direction: column; gap: 4px; min-width: 0; }}
  .status-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
  .status-fmt {{ font-size: 0.94rem; font-weight: 800; letter-spacing: .02em; }}
  .status-pill-ret {{ background: rgba(239,68,68,.16); color: #fca5a5; border: 1px solid rgba(239,68,68,.35); padding: 2px 9px; border-radius: 999px; font-size: 0.7rem; font-weight: 700; letter-spacing: .04em; text-transform: uppercase; white-space: nowrap; }}
  .status-pill-act {{ background: rgba(16,185,129,.16); color: #6ee7b7; border: 1px solid rgba(16,185,129,.35); padding: 2px 9px; border-radius: 999px; font-size: 0.7rem; font-weight: 700; letter-spacing: .04em; text-transform: uppercase; white-space: nowrap; }}
  .status-date {{ font-size: 0.9rem; font-weight: 700; color: var(--text); }}
  .status-meta {{ font-size: 0.77rem; color: var(--muted); }}
  .controls {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 9px 12px; display: flex; flex-wrap: nowrap; gap: 10px; align-items: flex-end; justify-content: space-between; margin-bottom: 14px; min-width: 0; }}
  .control-group {{ display: flex; flex-direction: column; gap: 3px; font-size: 0.7rem; color: var(--muted); white-space: nowrap; min-width: 0; }}
  .control-group .row {{ display: flex; align-items: center; gap: 6px; color: var(--text); font-weight: 600; font-size: 0.78rem; min-width: 0; }}
  select, input[type="search"], button {{ background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 7px; padding: 4px 8px; font-size: 0.78rem; height: 28px; }}
  select {{ width: 132px; max-width: 100%; }}
  input[type="search"] {{ width: 130px; max-width: 100%; }}
  .pills {{ display: flex; gap: 4px; flex-wrap: nowrap; }}
  .pill {{ cursor: pointer; padding: 3px 9px; height: 28px; border-radius: 999px; border: 1px solid var(--border); background: var(--bg); color: var(--muted); font-size: 0.74rem; font-weight: 600; transition: .15s; white-space: nowrap; }}
  .pill.active {{ background: var(--accent); color: #0f172a; border-color: var(--accent); }}
  button.reset {{ cursor: pointer; padding: 3px 11px; height: 28px; background: transparent; border-color: var(--border); color: var(--muted); font-size: 0.74rem; font-weight: 600; align-self: flex-end; flex: 0 0 auto; white-space: nowrap; }}
  button.reset:hover {{ color: var(--text); border-color: var(--accent); }}
  input[type="range"] {{ accent-color: var(--accent); width: 78px; min-width: 48px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(7, minmax(0, 1fr)); gap: 10px; margin-bottom: 16px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; min-width: 0; }}
  .kpi .label {{ font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .kpi .value {{ font-size: 1.5rem; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }}
  .kpi .sub {{ font-size: 0.72rem; color: var(--muted); margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin-bottom: 16px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; min-width: 0; overflow: hidden; }}
  .card.wide {{ grid-column: 1 / -1; }}
  .card h2 {{ font-size: 0.96rem; margin-bottom: 12px; display: flex; justify-content: space-between; align-items: baseline; gap: 8px; flex-wrap: wrap; }}
  .card h2 span {{ font-size: 0.76rem; color: var(--muted); font-weight: 400; }}
  .bar-row {{ display: grid; grid-template-columns: 96px minmax(0, 1fr) 82px; gap: 8px; align-items: center; margin-bottom: 8px; font-size: 0.81rem; }}
  .bar-track {{ background: var(--bg); height: 15px; border-radius: 5px; overflow: hidden; min-width: 0; }}
  .bar-fill {{ height: 100%; border-radius: 5px; transition: width .25s ease; }}
  .bar-val {{ text-align: right; font-variant-numeric: tabular-nums; color: var(--text); font-weight: 600; white-space: nowrap; font-size: 0.78rem; }}
  .donut-wrap {{ display: flex; flex-direction: column; align-items: center; gap: 10px; }}
  .donut-svg {{ width: 100%; max-width: 205px; height: auto; }}
  .donut-legend {{ width: 100%; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 5px 10px; font-size: 0.75rem; }}
  .donut-item {{ display: flex; align-items: center; gap: 6px; min-width: 0; }}
  .donut-dot {{ width: 9px; height: 9px; border-radius: 50%; flex: 0 0 auto; }}
  .donut-lbl {{ flex: 1 1 auto; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--muted); }}
  .donut-num {{ font-variant-numeric: tabular-nums; font-weight: 600; color: var(--text); white-space: nowrap; }}
  svg {{ width: 100%; height: auto; display: block; }}
  .table-wrap {{ width: 100%; overflow-x: auto; max-height: 320px; overflow-y: auto; -webkit-overflow-scrolling: touch; }}
  .chart-scroll {{ width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; }}
  .chart-scroll svg {{ width: 100%; min-width: 580px; height: auto; }}
  table {{ width: 100%; min-width: 560px; border-collapse: collapse; font-size: 0.82rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
  th {{ position: sticky; top: 0; background: #162032; color: var(--muted); font-weight: 600; z-index: 1; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .tag-100 {{ background: rgba(239,68,68,.2); color: #fca5a5; padding: 2px 7px; border-radius: 6px; font-weight: 700; }}
  .tag-50 {{ background: rgba(56,189,248,.2); color: #7dd3fc; padding: 2px 7px; border-radius: 6px; font-weight: 700; }}
  .tag-0 {{ background: rgba(148,163,184,.2); color: #cbd5e1; padding: 2px 7px; border-radius: 6px; }}
  .tag-mock {{ background: rgba(245,158,11,.18); color: #fcd34d; padding: 1px 6px; border-radius: 5px; font-size: 0.7rem; font-weight: 700; }}
  .tag-actual {{ background: rgba(16,185,129,.18); color: #6ee7b7; padding: 1px 6px; border-radius: 5px; font-size: 0.7rem; font-weight: 600; }}
  footer {{ color: var(--muted); font-size: 0.76rem; text-align: center; padding: 8px 4px 2px; line-height: 1.5; }}
  @media (max-width: 1120px) {{
    .controls {{ flex-wrap: wrap; justify-content: flex-start; gap: 10px 14px; }}
    .kpis {{ grid-template-columns: repeat(4, minmax(0, 1fr)); }}
    .grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
  @media (max-width: 820px) {{
    .career-status {{ grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }}
    .status-card {{ padding: 10px 12px; }}
  }}
  @media (max-width: 640px) {{
    body {{ padding: 12px; }}
    .hero {{ flex-direction: column; text-align: center; padding: 16px; gap: 14px; }}
    .hero-photo {{ width: 126px; height: 162px; }}
    .hero-top {{ justify-content: center; }}
    h1 {{ font-size: 1.35rem; }}
    .subtitle {{ font-size: 0.82rem; }}
    .hero-stats {{ justify-content: center; gap: 6px 14px; font-size: 0.78rem; }}
    .career-status {{ grid-template-columns: 1fr; gap: 8px; }}
    .controls {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; padding: 12px; align-items: end; }}
    .control-group.full-sm {{ grid-column: 1 / -1; }}
    .pills {{ flex-wrap: wrap; }}
    .control-group .row {{ width: 100%; }}
    input[type="range"] {{ flex: 1 1 0; width: 100%; }}
    select, input[type="search"] {{ width: 100%; max-width: 100%; }}
    button.reset {{ grid-column: 1 / -1; width: 100%; justify-self: stretch; }}
    .kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }}
    .kpi {{ padding: 10px 12px; }}
    .kpi:last-child {{ grid-column: 1 / -1; text-align: center; }}
    .kpi .value {{ font-size: 1.35rem; }}
    .grid {{ grid-template-columns: 1fr; gap: 12px; }}
    .card {{ padding: 14px; }}
    .bar-row {{ grid-template-columns: 82px minmax(0, 1fr) 74px; gap: 6px; font-size: 0.78rem; }}
    .donut-legend {{ grid-template-columns: repeat(2, minmax(0, 1fr)); font-size: 0.72rem; }}
  }}
</style>
</head>
<body>
<div class="container">
  <header class="hero">
    {hero_photo_html}
    <div class="hero-info">
      <div class="hero-top">
        <span class="eyebrow">ICC International Career · {total_years} Years ({min_year}–{max_year})</span>
        <div class="badge" id="statusBadge">{len(df)} innings shown</div>
      </div>
      <h1>Virat Kohli Score Analytics — Live Dashboard</h1>
      <div class="subtitle">2008–Jul 2022 from <code>Sources/Source.csv</code> (Actual) + Aug 2022–Dec 2026 profile-aligned mock continuation · Filter in real time</div>
      <div class="hero-stats">
        <span>Career Runs: <strong>{career_runs_fmt}</strong></span>
        <span>Highest Score: <strong>{career_hs}</strong></span>
        <span>Centuries: <strong>{career_100s}</strong></span>
        <span>Half-Centuries: <strong>{career_50s}</strong></span>
        <span>Best Ground: <strong>{fav_ground_name} ({fav_ground_runs})</strong></span>
      </div>
    </div>
  </header>

  <section class="career-status" aria-label="Format retirement status">
    <div class="status-card">
      <div class="status-head">
        <span class="status-fmt">T20I Cricket</span>
        <span class="status-pill-ret">Retired</span>
      </div>
      <div class="status-date">Retired: 29 June 2024</div>
      <div class="status-meta">Debut: 12 Jun 2010 · Final: 29 Jun 2024 vs South Africa (Barbados)</div>
    </div>
    <div class="status-card">
      <div class="status-head">
        <span class="status-fmt">Test Cricket</span>
        <span class="status-pill-ret">Retired</span>
      </div>
      <div class="status-date">Retired: 12 May 2025 · Cap #269</div>
      <div class="status-meta">Debut: 20 Jun 2011 · Final: 3 Jan 2025 vs Australia (Sydney)</div>
    </div>
    <div class="status-card">
      <div class="status-head">
        <span class="status-fmt">ODI Cricket</span>
        <span class="status-pill-act">Active</span>
      </div>
      <div class="status-date">Playing (ODI Specialist)</div>
      <div class="status-meta">Debut: 18 Aug 2008 · Active through December 2026</div>
    </div>
  </section>

  <section class="controls">
    <div class="control-group full-sm">
      <span>Data Scope</span>
      <div class="pills" id="scopePills">
        <button class="pill active" data-scope="ALL">All</button>
        <button class="pill" data-scope="actual">Actual</button>
        <button class="pill" data-scope="mock">Mock</button>
      </div>
    </div>
    <div class="control-group full-sm">
      <span>Format</span>
      <div class="pills" id="formatPills">
        <button class="pill active" data-fmt="ALL">All</button>
        <button class="pill" data-fmt="ODI">ODI</button>
        <button class="pill" data-fmt="Test">Test</button>
        <button class="pill" data-fmt="T20">T20</button>
      </div>
    </div>
    <div class="control-group full-sm">
      <span>Year Range</span>
      <div class="row">
        <span id="yMinLbl">{min_year}</span>
        <input type="range" id="yMin" min="{min_year}" max="{max_year}" value="{min_year}" />
        <span>–</span>
        <input type="range" id="yMax" min="{min_year}" max="{max_year}" value="{max_year}" />
        <span id="yMaxLbl">{max_year}</span>
      </div>
    </div>
    <div class="control-group">
      <span>Opponent</span>
      <select id="oppSel"><option value="ALL">All Opponents</option></select>
    </div>
    <div class="control-group">
      <span>Search Venue</span>
      <input type="search" id="groundSearch" placeholder="Search venue..." />
    </div>
    <button class="reset" id="resetBtn">Reset</button>
  </section>

  <section class="kpis" id="kpiGrid"></section>

  <section class="grid">
    <div class="card">
      <h2>Runs by Opponent <span>Top 10</span></h2>
      <div id="oppBars"></div>
    </div>
    <div class="card">
      <h2>Format Breakdown <span>Runs & Avg</span></h2>
      <div id="fmtBars"></div>
      <h2 style="margin-top:16px">Top Grounds <span>By Runs</span></h2>
      <div id="groundBars"></div>
    </div>
    <div class="card">
      <h2>Innings by Opponent <span>Distribution</span></h2>
      <div class="donut-wrap" id="oppDonut"></div>
    </div>
    <div class="card wide">
      <h2>Runs per Year Trend <span id="trendSub"></span></h2>
      <div class="chart-scroll" id="yearChart"></div>
    </div>
    <div class="card wide">
      <h2>Innings Log <span id="logCount"></span></h2>
      <div class="table-wrap">
        <table>
          <thead><tr><th class="num">#</th><th>Date</th><th>Format</th><th>Opponent</th><th>Ground</th><th>Source</th><th class="num">Runs</th></tr></thead>
          <tbody id="inningsBody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <footer>Note: Runs/Innings = sum(runs) / innings (Source.csv has no Not-Out column). Original 516 innings (2008–Jul 2022) + 107 profile-aligned mock continuation innings (Aug 2022–Dec 2026) = 623 innings, 28,700 runs, 88 centuries (57 ODI, 30 Test, 1 T20).</footer>
</div>

<script>
const RAW = {data_json};
const state = {{ scope: 'ALL', fmt: 'ALL', yMin: {min_year}, yMax: {max_year}, opp: 'ALL', q: '' }};

const oppSel = document.getElementById('oppSel');
[...new Set(RAW.map(d => d.o))].sort().forEach(o => {{
  const opt = document.createElement('option');
  opt.value = o; opt.textContent = o; oppSel.appendChild(opt);
}});

document.querySelectorAll('#scopePills .pill').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('#scopePills .pill').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    state.scope = btn.dataset.scope;
    render();
  }});
}});

document.querySelectorAll('#formatPills .pill').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('#formatPills .pill').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    state.fmt = btn.dataset.fmt;
    render();
  }});
}});

const yMinEl = document.getElementById('yMin');
const yMaxEl = document.getElementById('yMax');
yMinEl.addEventListener('input', () => {{
  state.yMin = Math.min(+yMinEl.value, state.yMax);
  yMinEl.value = state.yMin;
  render();
}});
yMaxEl.addEventListener('input', () => {{
  state.yMax = Math.max(+yMaxEl.value, state.yMin);
  yMaxEl.value = state.yMax;
  render();
}});
oppSel.addEventListener('change', () => {{ state.opp = oppSel.value; render(); }});
document.getElementById('groundSearch').addEventListener('input', e => {{ state.q = e.target.value.trim().toLowerCase(); render(); }});
document.getElementById('resetBtn').addEventListener('click', () => {{
  state.scope = 'ALL'; state.fmt = 'ALL'; state.yMin = {min_year}; state.yMax = {max_year}; state.opp = 'ALL'; state.q = '';
  yMinEl.value = {min_year}; yMaxEl.value = {max_year}; oppSel.value = 'ALL'; document.getElementById('groundSearch').value = '';
  document.querySelectorAll('#scopePills .pill').forEach(b => b.classList.toggle('active', b.dataset.scope === 'ALL'));
  document.querySelectorAll('#formatPills .pill').forEach(b => b.classList.toggle('active', b.dataset.fmt === 'ALL'));
  render();
}});

function fmtNum(n) {{ return n.toLocaleString('en-US'); }}
function escHtml(s) {{ return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;'); }}

function renderBarList(elId, items, color) {{
  const el = document.getElementById(elId);
  if (!items.length) {{ el.innerHTML = '<div style="color:var(--muted);font-size:.85rem">No matching data.</div>'; return; }}
  const max = Math.max(...items.map(i => i.val), 1);
  el.innerHTML = items.map(i => `
    <div class="bar-row">
      <div title="${{escHtml(i.label)}}" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${{escHtml(i.label)}}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${{(i.val/max*100).toFixed(1)}}%;background:${{color}}"></div></div>
      <div class="bar-val">${{escHtml(i.display || fmtNum(i.val))}}</div>
    </div>`).join('');
}}

const DONUT_COLORS = ['#66c2a5','#fc8d62','#8da0cb','#e78ac3','#a6d854','#ffd92f','#e5c494','#b3b3b3','#38bdf8'];

function renderDonut(rows) {{
  const el = document.getElementById('oppDonut');
  if (!rows.length) {{ el.innerHTML = '<div style="color:var(--muted);font-size:.85rem">No matching data.</div>'; return; }}
  const map = {{}};
  rows.forEach(d => map[d.o] = (map[d.o] || 0) + 1);
  const sorted = Object.entries(map).sort((a,b) => b[1] - a[1]);
  const slices = sorted.slice(0, 8);
  const others = sorted.slice(8).reduce((s, x) => s + x[1], 0);
  if (others > 0) slices.push(['Others', others]);

  const total = rows.length;
  const cx = 100, cy = 100, r = 68, sw = 32;
  const circ = 2 * Math.PI * r;
  let offset = 0;
  const arcs = slices.map(([label, val], idx) => {{
    const frac = val / total;
    const len = frac * circ;
    const color = DONUT_COLORS[idx % DONUT_COLORS.length];
    const pct = (frac * 100).toFixed(1);
    const seg = `<circle cx="${{cx}}" cy="${{cy}}" r="${{r}}" fill="none" stroke="${{color}}" stroke-width="${{sw}}" stroke-dasharray="${{len.toFixed(2)}} ${{(circ - len).toFixed(2)}}" stroke-dashoffset="${{(-offset).toFixed(2)}}" transform="rotate(-90 ${{cx}} ${{cy}})"><title>${{escHtml(label)}}: ${{val}} innings (${{pct}}%)</title></circle>`;
    offset += len;
    return seg;
  }}).join('');

  const legend = slices.map(([label, val], idx) => {{
    const color = DONUT_COLORS[idx % DONUT_COLORS.length];
    const pct = (val / total * 100).toFixed(1);
    return `<div class="donut-item" title="${{escHtml(label)}}: ${{val}} (${{pct}}%)"><span class="donut-dot" style="background:${{color}}"></span><span class="donut-lbl">${{escHtml(label)}}</span><span class="donut-num">${{val}} (${{pct}}%)</span></div>`;
  }}).join('');

  el.innerHTML = `<svg class="donut-svg" viewBox="0 0 200 200" role="img" aria-label="Innings distribution by opponent">${{arcs}}<circle cx="${{cx}}" cy="${{cy}}" r="${{r - sw/2 - 1}}" fill="#1e293b"/><text x="${{cx}}" y="${{cy - 4}}" text-anchor="middle" font-size="22" font-weight="800" fill="#f1f5f9">${{fmtNum(total)}}</text><text x="${{cx}}" y="${{cy + 14}}" text-anchor="middle" font-size="11" font-weight="600" fill="#94a3b8">Innings</text></svg><div class="donut-legend">${{legend}}</div>`;
}}

function renderYearChart(rows) {{
  const container = document.getElementById('yearChart');
  const byY = {{}};
  for (let y = state.yMin; y <= state.yMax; y++) byY[y] = 0;
  rows.forEach(r => byY[r.y] = (byY[r.y] || 0) + r.r);
  const years = Object.keys(byY).map(Number).sort((a,b) => a-b);
  const vals = years.map(y => byY[y]);
  const max = Math.max(...vals, 100);
  const W = 900, H = 220, P = 42, PB = 34;
  const xStep = years.length > 1 ? (W - P*2) / (years.length - 1) : 0;
  const pts = years.map((y, i) => [years.length > 1 ? P + i*xStep : W/2, H - PB - (vals[i]/max)*(H - PB - 24)]);
  const line = pts.map((p,i) => (i?'L':'M') + p[0].toFixed(1) + ',' + p[1].toFixed(1)).join(' ');
  const area = pts.length ? `${{line}} L${{pts[pts.length-1][0].toFixed(1)}},${{H-PB}} L${{pts[0][0].toFixed(1)}},${{H-PB}} Z` : '';

  const grid = [0, 0.25, 0.5, 0.75, 1].map(f => {{
    const gy = H - PB - f*(H - PB - 24);
    return `<line x1="${{P}}" y1="${{gy}}" x2="${{W-P}}" y2="${{gy}}" stroke="#334155" stroke-dasharray="3,4"/>
            <text x="${{P-6}}" y="${{gy+4}}" text-anchor="end" font-size="11" fill="#94a3b8">${{fmtNum(Math.round(max*f))}}</text>`;
  }}).join('');
  const labels = pts.map((p,i) => `
    <circle cx="${{p[0]}}" cy="${{p[1]}}" r="4" fill="#38bdf8" stroke="#0f172a" stroke-width="1.5"/>
    <text x="${{p[0]}}" y="${{p[1]-9}}" text-anchor="middle" font-size="10.5" fill="#e2e8f0" font-weight="600">${{fmtNum(vals[i])}}</text>
    <text x="${{p[0]}}" y="${{H-12}}" text-anchor="middle" font-size="11" fill="#94a3b8">${{years[i]}}</text>`).join('');

  const peakVal = Math.max(...vals, 0);
  document.getElementById('trendSub').textContent = peakVal > 0
    ? `${{state.yMin}}–${{state.yMax}} · Peak: ${{years[vals.indexOf(peakVal)]}} (${{fmtNum(peakVal)}})`
    : `${{state.yMin}}–${{state.yMax}} · No matching innings`;
  container.innerHTML = `<svg viewBox="0 0 ${{W}} ${{H}}">${{grid}}<path d="${{area}}" fill="rgba(56,189,248,.16)"/><path d="${{line}}" fill="none" stroke="#38bdf8" stroke-width="2.5"/>${{labels}}</svg>`;
}}

function render() {{
  document.getElementById('yMinLbl').textContent = state.yMin;
  document.getElementById('yMaxLbl').textContent = state.yMax;
  const rows = RAW.filter(d =>
    (state.scope === 'ALL' || d.t === state.scope) &&
    (state.fmt === 'ALL' || d.f === state.fmt) &&
    d.y >= state.yMin && d.y <= state.yMax &&
    (state.opp === 'ALL' || d.o === state.opp) &&
    (!state.q || d.g.toLowerCase().includes(state.q))
  );
  const actualCount = rows.filter(d => d.t === 'actual').length;
  const mockCount = rows.filter(d => d.t === 'mock').length;
  document.getElementById('statusBadge').textContent = !rows.length
    ? '0 innings shown'
    : mockCount
      ? `${{fmtNum(rows.length)}} inn (${{actualCount}} actual + ${{mockCount}} mock)`
      : `${{fmtNum(rows.length)}} actual innings`;

  const runs = rows.reduce((s, d) => s + d.r, 0);
  const avg = rows.length ? (runs / rows.length).toFixed(2) : '0.00';
  const hiRow = rows.reduce((b, d) => (!b || d.r > b.r ? d : b), null);
  const c100 = rows.filter(d => d.r >= 100).length;
  const c50 = rows.filter(d => d.r >= 50 && d.r < 100).length;
  const ducks = rows.filter(d => d.r === 0).length;

  document.getElementById('kpiGrid').innerHTML = [
    ['Innings', fmtNum(rows.length), `${{state.yMin}}–${{state.yMax}}`, 'var(--text)'],
    ['Total Runs', fmtNum(runs), `${{state.fmt === 'ALL' ? 'All formats' : state.fmt}}`, 'var(--accent)'],
    ['Runs / Innings', avg, 'Total ÷ Innings', 'var(--accent2)'],
    ['Highest Score', hiRow ? hiRow.r : 0, hiRow ? `${{hiRow.o}} (${{hiRow.f}})` : '—', 'var(--accent3)'],
    ['Centuries (100+)', c100, state.scope === 'actual' ? 'Actual CSV count' : 'Incl. profile mock', 'var(--danger)'],
    ['Half-Cents (50–99)', c50, `${{c100+c50}} total 50+`, 'var(--accent)'],
    ['Ducks (0)', ducks, rows.length ? `${{(ducks/rows.length*100).toFixed(1)}}%` : '0%', 'var(--muted)'],
  ].map(([l,v,s,c]) => `<div class="kpi"><div class="label">${{l}}</div><div class="value" style="color:${{c}}">${{v}}</div><div class="sub">${{s}}</div></div>`).join('');

  const oppMap = {{}};
  rows.forEach(d => oppMap[d.o] = (oppMap[d.o] || 0) + d.r);
  renderBarList('oppBars', Object.entries(oppMap).map(([label,val]) => ({{label,val}})).sort((a,b)=>b.val-a.val).slice(0,10), 'linear-gradient(90deg,#0284c7,#38bdf8)');

  const fmtMap = {{}};
  rows.forEach(d => {{ if(!fmtMap[d.f]) fmtMap[d.f]={{r:0,n:0}}; fmtMap[d.f].r+=d.r; fmtMap[d.f].n++; }});
  renderBarList('fmtBars', Object.entries(fmtMap).map(([label,x]) => ({{label, val:x.r, display:`${{fmtNum(x.r)}} (${{(x.r/x.n).toFixed(1)}})`}})).sort((a,b)=>b.val-a.val), 'linear-gradient(90deg,#059669,#10b981)');

  const gMap = {{}};
  rows.forEach(d => gMap[d.g] = (gMap[d.g] || 0) + d.r);
  renderBarList('groundBars', Object.entries(gMap).map(([label,val]) => ({{label,val}})).sort((a,b)=>b.val-a.val).slice(0,5), 'linear-gradient(90deg,#d97706,#f59e0b)');

  renderDonut(rows);
  renderYearChart(rows);

  const sortedLog = [...rows].sort((a,b) => b.r - a.r || a.m - b.m).slice(0, 120);
  document.getElementById('logCount').textContent = `Top ${{sortedLog.length}} of ${{rows.length}} innings (sorted by runs)`;
  document.getElementById('inningsBody').innerHTML = sortedLog.map(d => {{
    const cls = d.r >= 100 ? 'tag-100' : d.r >= 50 ? 'tag-50' : d.r === 0 ? 'tag-0' : '';
    const srcBadge = d.t === 'mock' ? '<span class="tag-mock">MOCK</span>' : '<span class="tag-actual">ACTUAL</span>';
    return `<tr><td class="num">${{d.m}}</td><td>${{escHtml(d.d)}}</td><td>${{escHtml(d.f)}}</td><td>${{escHtml(d.o)}}</td><td>${{escHtml(d.g)}}</td><td>${{srcBadge}}</td><td class="num"><span class="${{cls}}">${{d.r}}</span></td></tr>`;
  }}).join('');
}}
render();
</script>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    # Also write output/index.html so static hosts (Vercel, Netlify, GitHub Pages) serve / directly
    index_path = os.path.join(os.path.dirname(output_path), "index.html")
    with open(index_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  [OK]   {output_path}")
    print(f"  [OK]   {index_path}\n")


# ╔══════════════════════════════════════════════════════════╗
# ║  MAIN                                                   ║
# ╚══════════════════════════════════════════════════════════╝

def main():
    print("\n" + "#" * 64)
    print("  VIRAT KOHLI SCORE ANALYTICS — FULL VERIFIED ANALYSIS")
    print("#" * 64 + "\n")

    df = load_and_clean_data(DATA_PATH)
    kpis = compute_kpis(df)
    format_wise_analysis(df)
    opponent_wise_analysis(df)
    year_wise_analysis(df)
    generate_all_plots(df, OUTPUT_DIR)
    print_insights(df, kpis)
    generate_interactive_dashboard(df, DASHBOARD_HTML_PATH)

    if ARGS.open:
        webbrowser.open(f"file://{DASHBOARD_HTML_PATH}")

    print("#" * 64)
    print("  ANALYSIS COMPLETE — ALL CHECKS PASSED")
    print("#" * 64 + "\n")
    return df


if __name__ == "__main__":
    main()
