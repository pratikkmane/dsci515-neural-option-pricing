"""Recompute the headline numbers quoted in the report and the slides from the committed results, and print them next to the claims.

Reads results/tables/settings.csv, results/tables/h2_trends.csv, results/reproduction.json, results/repairs/summary.csv and the per-run JSON.
Usage: python scripts/verify_report_numbers.py > docs/report/number_audit.txt
"""
import csv, glob, json, os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
T = os.path.join(ROOT, "results", "tables")


def rows(path):
    return list(csv.DictReader(open(path)))


def f(x):
    return float(x) if x not in ("", None) else float("nan")


S = rows(os.path.join(T, "settings.csv"))
print("RUNS: primary", len(glob.glob(os.path.join(ROOT, "results", "runs", "*.json"))), " repairs", len(glob.glob(os.path.join(ROOT, "results", "repairs", "runs", "*.json"))))

# 1. accuracy against consistency (non-pointwise settings with RMSE 1.5e-3 .. 2.2e-3)
sel = [r for r in S if r["model"] != "pointwise" and 1.5e-3 <= f(r["rmse_iv"]) <= 2.2e-3]
v = [f(r["viol_all"]) for r in sel]
print(f"\n[accuracy vs consistency] settings with RMSE in [1.5e-3, 2.2e-3], not pointwise: {len(sel)}; violating surfaces {100*min(v):.1f}% to {100*max(v):.1f}%")

# 2. grid network size x noise
print("\n[grid_net elu w30d3] n, noise, seeds, RMSE(1e-3), violating all, interior")
for r in S:
    if r["name"] == "grid_net elu w30d3" and r["noise"] in ("0.0", "0.02") or (r["name"] == "grid_net elu w30d3" and f(r["noise"]) in (0.0, 0.02)):
        print(f"  n={r['n']:>7} noise={f(r['noise']):.3f} seeds={r['seeds']} RMSE {1e3*f(r['rmse_iv']):.2f} [{1e3*f(r['rmse_iv_lo']):.2f},{1e3*f(r['rmse_iv_hi']):.2f}] "
              f"viol {100*f(r['viol_all']):.2f}% [{100*f(r['viol_all_lo']):.2f},{100*f(r['viol_all_hi']):.2f}] interior {100*f(r['viol_interior']):.2f}% boundary {100*f(r['viol_boundary']):.2f}%")

# 3. baselines at 2,000
print("\n[baselines at n=2000] violating surfaces, noise 0 and 2%")
for name in ("ridge_poly", "gradient_boosting", "gaussian_process"):
    for r in S:
        if r["model"] == name and r["n"] == "2000" and f(r["noise"]) in (0.0, 0.02):
            print(f"  {name} noise={f(r['noise']):.2f} seeds={r['seeds']} viol {100*f(r['viol_all']):.1f}% interior {100*f(r['viol_interior']):.1f}% RMSE {1e3*f(r['rmse_iv']):.2f}e-3")

# 4. pointwise
print("\n[pointwise, n=10000]")
for r in S:
    if r["model"] == "pointwise":
        print(f"  {r['target']:5s} {r['activation']:8s} noise={f(r['noise']):.2f} seeds={r['seeds']} price RMSE {1e3*f(r['price_rmse']):.2f}e-3 IV RMSE {1e3*f(r['rmse_iv']):.1f}e-3 "
              f"viol {100*f(r['viol_all']):.2f}% unusable {100*f(r['unusable']):.1f}% dense viol {100*f(r['dense_viol']):.2f}%")

# 5. capacity
print("\n[capacity, n=10000, noise 2%]")
for r in S:
    if r["model"] == "grid_net" and r["n"] == "10000" and f(r["noise"]) == 0.02 and r["activation"] == "elu":
        print(f"  {r['name']:22s} seeds={r['seeds']} viol {100*f(r['viol_all']):.1f}% [{100*f(r['viol_all_lo']):.1f},{100*f(r['viol_all_hi']):.1f}] interior {100*f(r['viol_interior']):.1f}% RMSE {1e3*f(r['rmse_iv']):.2f}e-3")

# 6. H1 AUCs
print("\n[H1 AUC] pointwise iv error, relative curvature error, primary difference [CI]")
for r in S:
    if f(r["noise"]) in (0.0, 0.02) and r["n"] in ("2000", "10000") and r["auc_pointwise_iv"] != "":
        print(f"  {r['name']:26s} n={r['n']:>6} noise={f(r['noise']):.2f} AUCpw {f(r['auc_pointwise_iv']):.3f} AUCrel {f(r['auc_curvature_rel']):.3f} diff {f(r['auc_diff_primary']):+.3f} [{f(r['auc_diff_primary_lo']):+.3f},{f(r['auc_diff_primary_hi']):+.3f}]")

# 7. H2 paired contrasts
print("\n[H2 paired contrasts, grid_net w30d3]")
for r in rows(os.path.join(T, "h2_trends.csv")):
    if r["name"] == "grid_net elu w30d3" and ("noise 0.02 minus noise 0 at n=2000" in r["contrast"] or "n=2000 minus n=50000 at noise 0.02" in r["contrast"] or "noise 0.02 minus noise 0 at n=10000" in r["contrast"]):
        print(f"  {r['contrast']}: {100*f(r['diff']):+.2f} points [{100*f(r['diff_lo']):+.2f}, {100*f(r['diff_hi']):+.2f}]")

# 8. reproduction
d = json.load(open(os.path.join(ROOT, "results", "reproduction.json")))
print(f"\n[reproduction] RMSE iv {d['rmse_iv']:.6f}, mean rel {d['mean_rel_err_pct']:.3f}%, max rel {d['max_rel_err_pct']:.2f}%, n_train {d['n_train']}, n_test {d['n_test']}")

# 9. repairs
print("\n[repairs summary.csv] method, weight, noise, violating cells dense, IV RMSE, price RMSE")
for r in rows(os.path.join(ROOT, "results", "repairs", "summary.csv")):
    print(f"  {r['method']:18s} w={f(r['weight']):<6g} noise={f(r['noise']):.2f} viol {100*f(r['viol_dense_mean']):.3f}% [{100*f(r['viol_dense_lo']):.3f},{100*f(r['viol_dense_hi']):.3f}] "
          f"IV {100*f(r['rmse_iv_mean']):.2f} price {1e3*f(r['price_rmse_mean']):.2f}e-3 density_err {f(r['density_rmse_scaled_mean']):.3f}")
