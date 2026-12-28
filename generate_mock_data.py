"""
Generate Sources/Source_2008_2026_mock.csv by keeping all 516 original innings
from Sources/Source.csv untouched (tagged data_type='actual') and appending a
profile-aligned mock continuation for Aug 2022 - Dec 2026 (data_type='mock').

Real-world career milestones reflected in the mock continuation:
  - 2022 (Aug-Dec): Comeback phase; maiden T20I 100 (122 vs AFG) & ODI 100 vs BAN
  - 2023          : 2,048 runs, 8 centuries (186 Test vs AUS, 50th ODI 100 vs NZ)
  - 2024          : 655 runs, 1 century; retired from T20Is after Jun 2024 WC Final
  - 2025          : 674 runs, 3 ODI centuries; retired from Tests in May 2025
  - 2026          : 17 ODIs, 892 runs, 4 ODI centuries (ODI specialist through Dec 2026)

IMPORTANT: Rows with data_type='mock' are estimated/synthetic match-level records
constructed to mirror Virat Kohli's 2022-2026 career profile for analytics demos.
Original 2008-Jul 2022 data remains untouched in Sources/Source.csv.
"""

import csv
import os
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_CSV = os.path.join(BASE_DIR, "Sources", "Source.csv")
OUT_CSV = os.path.join(BASE_DIR, "Sources", "Source_2008_2026_mock.csv")

# Format: (runs, opponent, ground, date_str, match_format)
MOCK_CONTINUATION = [
    # ── 2022 (Aug-Dec) · 14 innings · 722 runs · 2x100 (1 T20, 1 ODI) · 4x50 ──
    (35, "Pakistan", "Dubai(DSC)", "28Aug2022", "T20"),
    (59, "HongKong", "Dubai(DSC)", "31Aug2022", "T20"),
    (60, "Pakistan", "Dubai(DSC)", "4Sep2022", "T20"),
    (0, "SriLanka", "Dubai(DSC)", "6Sep2022", "T20"),
    (122, "Afghanistan", "Dubai(DSC)", "8Sep2022", "T20"),
    (63, "Australia", "Hyderabad(Deccan)", "25Sep2022", "T20"),
    (49, "SouthAfrica", "Guwahati", "2Oct2022", "T20"),
    (82, "Pakistan", "Melbourne", "23Oct2022", "T20"),
    (62, "Netherlands", "Sydney", "27Oct2022", "T20"),
    (12, "SouthAfrica", "Perth", "30Oct2022", "T20"),
    (26, "Bangladesh", "Adelaide", "2Nov2022", "T20"),
    (16, "Zimbabwe", "Melbourne", "6Nov2022", "T20"),
    (23, "England", "Adelaide", "10Nov2022", "T20"),
    (113, "Bangladesh", "Chattogram", "10Dec2022", "ODI"),

    # ── 2023 · 36 innings · 2,048 runs · 8x100 (6 ODI, 2 Test) · 10x50 ──
    (113, "SriLanka", "Guwahati", "10Jan2023", "ODI"),
    (4, "SriLanka", "Kolkata", "12Jan2023", "ODI"),
    (166, "SriLanka", "Thiruvananthapuram", "15Jan2023", "ODI"),
    (11, "NewZealand", "Hyderabad(Deccan)", "18Jan2023", "ODI"),
    (36, "NewZealand", "Indore", "24Jan2023", "ODI"),
    (12, "Australia", "Nagpur", "9Feb2023", "Test"),
    (44, "Australia", "Delhi", "17Feb2023", "Test"),
    (20, "Australia", "Delhi", "17Feb2023", "Test"),
    (22, "Australia", "Indore", "1Mar2023", "Test"),
    (13, "Australia", "Indore", "1Mar2023", "Test"),
    (186, "Australia", "Ahmedabad", "9Mar2023", "Test"),
    (31, "Australia", "Visakhapatnam", "19Mar2023", "ODI"),
    (54, "Australia", "Chennai", "22Mar2023", "ODI"),
    (14, "Australia", "TheOval", "7Jun2023", "Test"),
    (49, "Australia", "TheOval", "7Jun2023", "Test"),
    (76, "WestIndies", "Roseau", "12Jul2023", "Test"),
    (121, "WestIndies", "PortofSpain", "20Jul2023", "Test"),
    (3, "Pakistan", "Pallekele", "2Sep2023", "ODI"),
    (122, "Pakistan", "Colombo(RPS)", "10Sep2023", "ODI"),
    (3, "SriLanka", "Colombo(RPS)", "12Sep2023", "ODI"),
    (56, "Australia", "Rajkot", "27Sep2023", "ODI"),
    (85, "Australia", "Chennai", "8Oct2023", "ODI"),
    (55, "Afghanistan", "Delhi", "11Oct2023", "ODI"),
    (16, "Pakistan", "Ahmedabad", "14Oct2023", "ODI"),
    (103, "Bangladesh", "Pune", "19Oct2023", "ODI"),
    (95, "NewZealand", "Dharamsala", "22Oct2023", "ODI"),
    (0, "England", "Lucknow", "29Oct2023", "ODI"),
    (88, "SriLanka", "Wankhede", "2Nov2023", "ODI"),
    (101, "SouthAfrica", "Kolkata", "5Nov2023", "ODI"),
    (51, "Netherlands", "Bengaluru", "12Nov2023", "ODI"),
    (117, "NewZealand", "Wankhede", "15Nov2023", "ODI"),
    (54, "Australia", "Ahmedabad", "19Nov2023", "ODI"),
    (76, "SouthAfrica", "Centurion", "26Dec2023", "Test"),
    (20, "SouthAfrica", "Centurion", "26Dec2023", "Test"),
    (10, "WestIndies", "Kingston", "29Dec2023", "Test"),
    (21, "WestIndies", "Kingston", "29Dec2023", "Test"),

    # ── 2024 · 22 innings · 655 runs · 1x100 (Test) · 2x50 · T20I farewell Jun 2024 ──
    (46, "SouthAfrica", "CapeTown", "3Jan2024", "Test"),
    (12, "SouthAfrica", "CapeTown", "3Jan2024", "Test"),
    (29, "Afghanistan", "Indore", "14Jan2024", "T20"),
    (0, "Afghanistan", "Bengaluru", "17Jan2024", "T20"),
    (1, "Ireland", "NewYork", "5Jun2024", "T20"),
    (4, "Pakistan", "NewYork", "9Jun2024", "T20"),
    (0, "U.S.A.", "NewYork", "12Jun2024", "T20"),
    (24, "Afghanistan", "Bridgetown", "20Jun2024", "T20"),
    (37, "Bangladesh", "NorthSound", "22Jun2024", "T20"),
    (0, "Australia", "GrosIslet", "24Jun2024", "T20"),
    (9, "England", "Providence", "27Jun2024", "T20"),
    (76, "SouthAfrica", "Bridgetown", "29Jun2024", "T20"),  # Final T20I
    (24, "SriLanka", "Colombo(RPS)", "2Aug2024", "ODI"),
    (14, "SriLanka", "Colombo(RPS)", "4Aug2024", "ODI"),
    (20, "SriLanka", "Colombo(RPS)", "7Aug2024", "ODI"),
    (16, "Bangladesh", "Chennai", "19Sep2024", "Test"),
    (17, "Bangladesh", "Chennai", "19Sep2024", "Test"),
    (47, "Bangladesh", "Kanpur", "27Sep2024", "Test"),
    (70, "NewZealand", "Bengaluru", "16Oct2024", "Test"),
    (100, "Australia", "Perth", "22Nov2024", "Test"),
    (11, "Australia", "Adelaide", "6Dec2024", "Test"),
    (98, "Australia", "Melbourne", "26Dec2024", "Test"),

    # ── 2025 · 18 innings · 674 runs · 3x100 (ODI) · 4x50 · Test farewell Jan/May 2025 ──
    (17, "Australia", "Sydney", "3Jan2025", "Test"),
    (6, "Australia", "Sydney", "3Jan2025", "Test"),       # Final Test
    (5, "England", "Cuttack", "9Feb2025", "ODI"),
    (52, "England", "Ahmedabad", "12Feb2025", "ODI"),
    (22, "Bangladesh", "Dubai(DSC)", "20Feb2025", "ODI"),
    (100, "Pakistan", "Dubai(DSC)", "23Feb2025", "ODI"),
    (11, "NewZealand", "Dubai(DSC)", "2Mar2025", "ODI"),
    (84, "Australia", "Dubai(DSC)", "4Mar2025", "ODI"),
    (1, "NewZealand", "Dubai(DSC)", "9Mar2025", "ODI"),
    (0, "Australia", "Perth", "19Oct2025", "ODI"),
    (0, "Australia", "Adelaide", "23Oct2025", "ODI"),
    (74, "Australia", "Sydney", "25Oct2025", "ODI"),
    (104, "SouthAfrica", "Ranchi", "30Nov2025", "ODI"),
    (102, "SouthAfrica", "Raipur", "3Dec2025", "ODI"),
    (65, "SouthAfrica", "Visakhapatnam", "6Dec2025", "ODI"),
    (12, "SriLanka", "Guwahati", "14Dec2025", "ODI"),
    (14, "SriLanka", "Kolkata", "17Dec2025", "ODI"),
    (5, "SriLanka", "Pune", "20Dec2025", "ODI"),

    # ── 2026 · 17 ODI innings · 892 runs · 4x100 (ODI) · 4x50 · ODI specialist ──
    (93, "NewZealand", "Vadodara", "11Jan2026", "ODI"),
    (23, "NewZealand", "Rajkot", "14Jan2026", "ODI"),
    (112, "NewZealand", "Indore", "18Jan2026", "ODI"),
    (64, "England", "Nagpur", "12Feb2026", "ODI"),
    (38, "England", "Wankhede", "15Feb2026", "ODI"),
    (104, "England", "Ahmedabad", "18Feb2026", "ODI"),
    (14, "Bangladesh", "Mirpur", "18Jun2026", "ODI"),
    (57, "Bangladesh", "Mirpur", "21Jun2026", "ODI"),
    (31, "WestIndies", "PortofSpain", "14Aug2026", "ODI"),
    (108, "WestIndies", "Kingston", "17Aug2026", "ODI"),
    (44, "Australia", "Bengaluru", "19Sep2026", "ODI"),
    (18, "Australia", "Hyderabad(Deccan)", "22Sep2026", "ODI"),
    (61, "Australia", "Chennai", "25Sep2026", "ODI"),
    (7, "SouthAfrica", "CapeTown", "12Nov2026", "ODI"),
    (11, "SouthAfrica", "Johannesburg", "15Nov2026", "ODI"),
    (0, "SriLanka", "Colombo(RPS)", "5Dec2026", "ODI"),
    (107, "SriLanka", "Colombo(RPS)", "8Dec2026", "ODI"),
]


def build_extended_csv(src_csv: str = SRC_CSV, out_csv: str = OUT_CSV):
    with open(src_csv, "r", newline="", encoding="utf-8") as f:
        actual_rows = list(csv.DictReader(f))

    out_rows = []
    running_total = 0
    match_no = 0
    last_index = 0

    for row in actual_rows:
        runs = int(row["runs"])
        match_no += 1
        running_total += runs
        last_index = int(row["index"])
        out_rows.append({
            "index": last_index,
            "runs": runs,
            "opponent": row["opponent"].strip(),
            "ground": row["ground"].strip(),
            "date": row["date"].strip(),
            "match": row["match"].strip(),
            "Match_No": match_no,
            "total": running_total,
            "data_type": "actual",
        })

    prev_date = datetime.strptime(actual_rows[-1]["date"].strip(), "%d%b%Y")
    for offset, (runs, opp, ground, date_str, fmt) in enumerate(MOCK_CONTINUATION, start=1):
        d = datetime.strptime(date_str, "%d%b%Y")
        assert d >= prev_date, f"Date out of order: {date_str} < {prev_date.date()}"
        prev_date = d
        match_no += 1
        running_total += runs
        out_rows.append({
            "index": last_index + offset,
            "runs": runs,
            "opponent": opp,
            "ground": ground,
            "date": date_str,
            "match": fmt,
            "Match_No": match_no,
            "total": running_total,
            "data_type": "mock",
        })

    fieldnames = ["index", "runs", "opponent", "ground", "date", "match", "Match_No", "total", "data_type"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    return out_rows


if __name__ == "__main__":
    rows = build_extended_csv()
    from collections import defaultdict
    by_y = defaultdict(lambda: [0, 0, 0, 0])
    by_f = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        y = datetime.strptime(r["date"], "%d%b%Y").year
        runs = r["runs"]
        for bucket in (by_y[y], by_f[r["match"]]):
            bucket[0] += 1
            bucket[1] += runs
            bucket[2] += (runs >= 100)
            bucket[3] += (50 <= runs < 100)

    print(f"Wrote {len(rows)} rows to {OUT_CSV}")
    print(f"Total runs: {rows[-1]['total']:,}")
    print("\nBy Year (2022-2026):")
    for y in range(2022, 2027):
        n, rs, c100, c50 = by_y[y]
        print(f"  {y}: {n:2d} inn | {rs:4d} runs | {c100}x100 | {c50}x50")
    print("\nMock-only (Aug 2022-2026):")
    m_by_y = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        if r["data_type"] == "mock":
            y = datetime.strptime(r["date"], "%d%b%Y").year
            runs = r["runs"]
            m_by_y[y][0] += 1
            m_by_y[y][1] += runs
            m_by_y[y][2] += (runs >= 100)
            m_by_y[y][3] += (50 <= runs < 100)
    for y in range(2022, 2027):
        n, rs, c100, c50 = m_by_y[y]
        print(f"  {y}: {n:2d} inn | {rs:4d} runs | {c100}x100 | {c50}x50")
    print("\nTotal by Format (2008-2026):")
    for f, (n, rs, c100, c50) in sorted(by_f.items()):
        print(f"  {f:4s}: {n:3d} inn | {rs:6d} runs | {c100:2d}x100 | {c50:2d}x50")
