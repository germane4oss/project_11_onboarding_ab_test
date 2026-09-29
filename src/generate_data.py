"""Generate synthetic A/B test data for the fitness-app onboarding experiment.

4,000 users, 50/50 randomized into control (old onboarding) and treatment
(redesigned onboarding). Columns record signup context and 7/14/30-day
retention. The redesigned flow helps mobile-first users strongly and desktop
users not at all; the overall effect is diluted. Seed 42.
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
N_USERS = 4000
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

BASE_RET = {"week1": 0.62, "day30": 0.22}
TREAT_DAY30_LIFT = {"mobile_first": 0.070, "desktop": 0.000, "tablet": 0.015}


def generate_dataset():
    DATA_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    device = rng.choice(["mobile_first", "desktop", "tablet"], size=N_USERS,
                        p=[0.55, 0.35, 0.10])
    age_band = rng.choice(["18-29", "30-44", "45+"], size=N_USERS, p=[0.40, 0.40, 0.20])
    plan = rng.choice(["monthly", "annual"], size=N_USERS, p=[0.70, 0.30])
    variant = rng.choice(["control", "treatment"], size=N_USERS, p=[0.5, 0.5])

    p30 = np.array([BASE_RET["day30"] + (lift if v == "treatment" else 0.0)
                    for lift, v in zip([TREAT_DAY30_LIFT[d] for d in device], variant)])
    # plan effect: annual members retain better regardless of variant
    p30 += np.where(plan == "annual", 0.05, 0.0)
    day30 = (rng.random(N_USERS) < p30).astype(int)

    p7 = BASE_RET["week1"] + 0.10 * day30 + np.where(plan == "annual", 0.04, 0.0)
    week1 = (rng.random(N_USERS) < p7).astype(int)
    p14 = 0.35 + 0.45 * week1 + 0.15 * day30
    day14 = (rng.random(N_USERS) < p14).astype(int)

    df = pd.DataFrame({
        "user_id": np.arange(1, N_USERS + 1),
        "variant": variant, "device": device, "age_band": age_band, "plan": plan,
        "week1_retained": week1, "day14_retained": day14, "day30_retained": day30,
    })
    df.to_csv(DATA_DIR / "onboarding_ab_test.csv", index=False)
    return df


if __name__ == "__main__":
    df = generate_dataset()
    print(f"wrote onboarding_ab_test.csv: {len(df)} users")
    rates = df.groupby("variant")["day30_retained"].mean().round(4)
    print(f"day30 retention by variant: {rates.to_dict()}")
    seg = df.groupby(["device", "variant"])["day30_retained"].mean().unstack().round(4)
    print(seg.to_string())
