"""County characteristics of the MMR change groups.

Joins out/county_change.csv (MMR repo) with USDA ERS county files and asks:
1. Do the change groups differ in population, income, poverty, education, rurality?
2. Is the "rise" group mostly small counties (noise / regression to the mean)?
3. Within states, which characteristics go with larger declines?

Usage: python covariates.py out/county_change.csv data/usda out
(the five USDA ERS files are downloaded by hand into data/usda; see README)
"""
import sys, pathlib, glob
import numpy as np
import pandas as pd

cc_path, usda, out = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)

def load(pattern, fips_col, attrs):
    f = glob.glob(str(usda / pattern))[0]
    d = pd.read_csv(f, encoding="latin-1", dtype=str)
    d = d[d.iloc[:, 3].isin(attrs)]
    d["FIPS5"] = d[fips_col].str.zfill(5)
    w = d.pivot_table(index="FIPS5", columns=d.columns[3], values="Value", aggfunc="first")
    return w.apply(pd.to_numeric, errors="coerce")

pop = load("*PopulationEstimates*", "FIPStxt", ["POP_ESTIMATE_2023"])
inc = load("*Unemployment*", "FIPS_Code", ["Median_Household_Income_2022"])
pov = load("*Poverty*", "FIPS_Code", ["PCTPOVALL_2023", "PCTPOV517_2023"])
edu = load("*Education*", "FIPS Code", ["Percent of adults with a bachelor's degree or higher, 2019-23"])
ruc = load("*Ruralurban*", "FIPS", ["RUCC_2023"])
cov = pop.join([inc, pov, edu, ruc], how="outer")
cov.columns = ["pop_2023", "income_2022", "pov_all", "pov_5_17", "bachelor_pct", "rucc"]
cov["metro"] = (cov.rucc <= 3).astype(float).where(cov.rucc.notna())

cc = pd.read_csv(cc_path, dtype={"FIPS5": str})
m = cc.merge(cov, left_on="FIPS5", right_index=True, how="left")
unmatched = m[m.pop_2023.isna()]
print("counties:", len(cc), "| matched to USDA:", int(m.pop_2023.notna().sum()))
print("unmatched by state:", unmatched.State.value_counts().to_dict())

k = m[m.cls_thr1.notna() & m.pop_2023.notna()].copy()
ORDER = ["יציב", "ירידה והתאוששות", "ירידה שלא התאוששה", "עלייה"]
desc = k.groupby("cls_thr1").agg(
    n=("FIPS5", "size"),
    pop_median=("pop_2023", "median"),
    small_pct=("pop_2023", lambda x: (x < 10000).mean() * 100),
    income_median=("income_2022", "median"),
    pov_517_median=("pov_5_17", "median"),
    bachelor_median=("bachelor_pct", "median"),
    metro_pct=("metro", lambda x: x.mean() * 100),
).reindex(ORDER).round(1)
print("\n== 1. characteristics by group (threshold 1 point)\n", desc.to_string())
desc.to_csv(out / "groups_characteristics.csv", encoding="utf-8-sig")

# 2. Noise: year-to-year volatility before COVID vs population
yrs = ["SY2017_18", "SY2018_19", "SY2019_20"]
k["pre_jump"] = (k.SY2019_20 - k.SY2018_19).abs()
k["pop_band"] = pd.cut(k.pop_2023, [0, 10_000, 50_000, 250_000, 1e9],
                       labels=["מתחת ל-10 אלף", "10 עד 50 אלף", "50 עד 250 אלף", "מעל 250 אלף"])
noise = k.groupby("pop_band", observed=True).agg(
    n=("FIPS5", "size"),
    pre_jump_median=("pre_jump", "median"),
    rise_pct=("cls_thr1", lambda x: (x == "עלייה").mean() * 100),
    abs_change_median=("chg", lambda x: x.abs().median()),
).round(2)
print("\n== 2. noise by population size\n", noise.to_string())
noise.to_csv(out / "noise_by_size.csv", encoding="utf-8-sig")

# 3. Within-state association: change ~ characteristics + baseline + state fixed effects
r = k.dropna(subset=["chg", "income_2022", "pov_5_17", "bachelor_pct", "metro"]).copy()
r["base"] = r.SY2019_20
r["log_pop"] = np.log10(r.pop_2023)
r["income_10k"] = r.income_2022 / 10_000
r["bach_10"] = r.bachelor_pct / 10
r["pov_10"] = r.pov_5_17 / 10
Xcols = ["base", "log_pop", "income_10k", "pov_10", "bach_10", "metro"]
X = pd.concat([r[Xcols], pd.get_dummies(r.State, drop_first=True, dtype=float)], axis=1).astype(float)
X.insert(0, "const", 1.0)
y = r.chg.to_numpy()
Xa = X.to_numpy()
beta = np.linalg.lstsq(Xa, y, rcond=None)[0]
res = y - Xa @ beta
inv = np.linalg.pinv(Xa.T @ Xa)
meat = np.zeros((Xa.shape[1],) * 2)
g = r.State.to_numpy()
for s in np.unique(g):
    sc = Xa[g == s].T @ res[g == s]
    meat += np.outer(sc, sc)
G, n, p = len(np.unique(g)), len(y), Xa.shape[1]
V = inv @ meat @ inv * G / (G - 1) * (n - 1) / (n - p)
se = np.sqrt(np.diag(V))
labels = {"base": "בסיס 2019-20 (לנקודה)", "log_pop": "אוכלוסייה (פי 10)",
          "income_10k": "הכנסה חציונית (10 אלף דולר)", "pov_10": "עוני בגילי 5 עד 17 (10 נקודות)",
          "bach_10": "בעלי תואר ראשון (10 נקודות)", "metro": "מחוז מטרופוליני"}
rows = []
for i, c in enumerate(X.columns):
    if c in labels:
        rows.append([labels[c], round(beta[i], 2), round(beta[i] - 1.96 * se[i], 2), round(beta[i] + 1.96 * se[i], 2)])
reg = pd.DataFrame(rows, columns=["משתנה", "מקדם", "גבול תחתון", "גבול עליון"])
print(f"\n== 3. change ~ characteristics, state fixed effects, SE clustered by state (n={n}, states={G})\n",
      reg.to_string(index=False))
reg.to_csv(out / "within_state_model.csv", index=False, encoding="utf-8-sig")
