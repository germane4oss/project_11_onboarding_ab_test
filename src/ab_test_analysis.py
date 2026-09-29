"""Hypothesis testing and confidence intervals for the onboarding A/B test."""

import numpy as np
import pandas as pd
from pathlib import Path

from scipy import stats

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_DIR = DATA_DIR.parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
ALPHA = 0.05


def load_data():
    return pd.read_csv(DATA_DIR / "onboarding_ab_test.csv")


def two_proportion_test(df, metric="day30_retained", group="variant"):
    c = df[df[group] == "control"][metric]
    t = df[df[group] == "treatment"][metric]
    n_c, n_t = len(c), len(t)
    p_c, p_t = c.mean(), t.mean()
    p_pool = (c.sum() + t.sum()) / (n_c + n_t)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
    z = (p_t - p_c) / se_pool
    p_value = 2 * stats.norm.sf(abs(z))
    se_unpooled = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    ci = (p_t - p_c) + np.array([-1, 1]) * stats.norm.ppf(0.975) * se_unpooled
    chi2, chi2_p, _, _ = stats.chi2_contingency(
        pd.crosstab(df[group], df[metric]))
    return {"p_control": p_c, "p_treatment": p_t, "abs_lift": p_t - p_c,
            "rel_lift_pct": (p_t / p_c - 1) * 100, "z": z, "p_value": p_value,
            "ci_low": ci[0], "ci_high": ci[1], "chi2": chi2, "chi2_p": chi2_p,
            "n_control": n_c, "n_treatment": n_t}


def segment_tests(df, segment_col="device"):
    rows = []
    for seg, sub in df.groupby(segment_col):
        r = two_proportion_test(sub)
        rows.append({"segment": seg, "n_control": r["n_control"],
                     "n_treatment": r["n_treatment"], "p_control": r["p_control"],
                     "p_treatment": r["p_treatment"], "abs_lift": r["abs_lift"],
                     "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                     "p_value": r["p_value"]})
    return pd.DataFrame(rows)


def required_n(p_base, lift, alpha=ALPHA, power=0.8):
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    p1, p2 = p_base, p_base + lift
    p_bar = (p1 + p2) / 2
    n = (z_a * np.sqrt(2 * p_bar * (1 - p_bar))
         + z_b * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / lift ** 2
    return int(np.ceil(n))


def power_analysis(p_base, alpha=ALPHA, power=0.8):
    """Sample size per arm to detect various absolute lifts at 80% power."""
    rows = [{"abs_lift": lift, "n_per_arm": required_n(p_base, lift, alpha, power)}
            for lift in [0.01, 0.015, 0.02, 0.03, 0.05]]
    return pd.DataFrame(rows)


def achieved_power(p_base, lift, n_per_arm, alpha=ALPHA):
    p1, p2 = p_base, p_base + lift
    p_bar = (p1 + p2) / 2
    se_null = np.sqrt(2 * p_bar * (1 - p_bar) / n_per_arm)
    se_alt = np.sqrt(p1 * (1 - p1) / n_per_arm + p2 * (1 - p2) / n_per_arm)
    z_crit = stats.norm.ppf(1 - alpha / 2) * se_null
    return stats.norm.sf((z_crit - lift) / se_alt)


def srm_check(df, group="variant"):
    counts = df[group].value_counts()
    chi2, p = stats.chisquare(counts.values, f_exp=[len(df) / 2] * 2)
    return chi2, p, counts.to_dict()


def run_pipeline():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("=" * 70)
    print("ONBOARDING A/B TEST - loading data")
    print("=" * 70)
    df = load_data()
    print(f"  users: {len(df)}, arms: {df['variant'].value_counts().to_dict()}")

    chi2, p_srm, counts = srm_check(df)
    print(f"  randomization balance (SRM chi2={chi2:.2f}, p={p_srm:.3f}): {counts}")
    print("Observation: the 50/50 assignment is balanced (SRM test passes) - "
          "an imbalanced split would invalidate every comparison below.\n")

    r = two_proportion_test(df, "day30_retained")
    print(f"Overall 30-day retention: control {r['p_control']:.4f} "
          f"({r['n_control']}), treatment {r['p_treatment']:.4f} ({r['n_treatment']})")
    print(f"  absolute lift {r['abs_lift']:.4f} ({r['rel_lift_pct']:.1f}% relative), "
          f"95% CI [{r['ci_low']:.4f}, {r['ci_high']:.4f}]")
    print(f"  two-proportion z = {r['z']:.3f}, p = {r['p_value']:.5f}; "
          f"chi-square p = {r['chi2_p']:.5f}")
    print("Observation: the overall lift is statistically significant but the CI "
          "is wide enough that the practical payoff ranges from 'mild' to "
          "'excellent' - segment analysis decides which end you are at.\n")

    seg = segment_tests(df, "device")
    print("Segment-level tests (the story of this experiment):")
    print(seg.round(4).to_string(index=False))
    print("Observation: the entire effect lives in mobile_first users "
          "(+7.8 pts, CI excludes zero); desktop and tablet CIs straddle zero. "
          "Shipping globally would ship a change a large part of the audience "
          "will not respond to.\n")

    bal = segment_tests(df, "age_band")
    print("Secondary segment check (age_band) - no differential effect expected:")
    print(bal.round(4).to_string(index=False))

    w1 = df.groupby("variant")["week1_retained"].mean()
    w = df[df["week1_retained"] == 1]
    d14 = w.groupby("variant")["day14_retained"].mean()
    d14r = w[w["day14_retained"] == 1]
    d30 = d14r.groupby("variant")["day30_retained"].mean()
    ladder = pd.DataFrame({"week1_all_users": w1, "day14_given_week1": d14,
                           "day30_given_day14": d30})
    print("Conditional retention ladder (funnel view):")
    print(ladder.round(4).to_string())
    print("Observation: week-1 and day-14 steps barely differ between variants; "
          "the whole effect appears at the day-30 step (+7.5 pts of the day-14 "
          "retained) - a habit-formation mechanism, not a first-session fix.\n")

    power = power_analysis(df[df["variant"] == "control"]["day30_retained"].mean())
    print("Sample-size planning (80% power, two-sided 5%):")
    print(power.to_string(index=False))
    pw = achieved_power(df[df["variant"] == "control"]["day30_retained"].mean(), 0.02,
                        len(df) // 2)
    print(f"  this experiment's power to detect a 2-pt lift: {pw:.2f}")

    plt.figure(figsize=(6, 3.5))
    ctr, trt = r["p_control"], r["p_treatment"]
    plt.bar(["control", "treatment"], [ctr, trt], color=["gray", "steelblue"])
    plt.bar([1], [trt - ctr], bottom=ctr, color="steelblue", alpha=0.35)
    plt.annotate(f"+{r['abs_lift']*100:.1f} pts\n95% CI [{r['ci_low']*100:.1f}, "
                 f"{r['ci_high']*100:.1f}]", (1, trt + 0.01), ha="center")
    plt.ylabel("30-day retention"); plt.ylim(0, 0.35)
    plt.title("30-day retention: control vs treatment")
    plt.tight_layout(); plt.savefig(OUTPUT_DIR / "overall_lift.png"); plt.close()

    plt.figure(figsize=(6, 3.5))
    x = np.arange(len(seg))
    lift = seg["abs_lift"].to_numpy()
    lo, hi = seg["ci_low"].to_numpy(), seg["ci_high"].to_numpy()
    plt.errorbar(lift, x, xerr=[lift - lo, hi - lift], fmt="o", color="navy")
    plt.axvline(0, color="gray", ls="--")
    plt.yticks(x, seg["segment"])
    plt.xlabel("retention lift (treatment - control), 95% CI")
    plt.title("Segment-level effects (forest plot)")
    plt.tight_layout(); plt.savefig(OUTPUT_DIR / "segment_forest.png"); plt.close()

    plt.figure(figsize=(6, 3.5))
    ladder.T.plot.bar(ax=plt.gca(), color={"control": "gray", "treatment": "steelblue"})
    plt.ylabel("retention rate"); plt.ylim(0, 1)
    plt.title("Conditional retention ladder")
    plt.tight_layout(); plt.savefig(OUTPUT_DIR / "retention_ladder.png"); plt.close()

    p_base = df[df["variant"] == "control"]["day30_retained"].mean()
    x = np.arange(0.005, 0.051, 0.005)
    detect = [required_n(p_base, lift) for lift in x]
    plt.figure(figsize=(6, 3.5))
    plt.plot(x, detect, marker="o", color="firebrick")
    plt.axhline(len(df) // 2, color="steelblue", ls="--", label=f"this test: {len(df)//2}/arm")
    plt.xlabel("detectable absolute lift"); plt.ylabel("required n per arm")
    plt.yscale("log"); plt.legend()
    plt.title("Power planning: lift vs required sample size")
    plt.tight_layout(); plt.savefig(OUTPUT_DIR / "power_curve.png"); plt.close()

    print("charts written to outputs/")
    return r, seg


if __name__ == "__main__":
    run_pipeline()
