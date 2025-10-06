import numpy as np
import pandas as pd
from pathlib import Path

# Set random seed for reproducibility
rng = np.random.default_rng(42)

# File paths
pop_path = Path("users.csv")
diag_path = Path("health.csv")

# --- Population dataset ---
n_users = 100

# Generate random 6-digit user IDs
user_ids = rng.choice(np.arange(100000, 999999), size=n_users, replace=False)

birthdays = pd.to_datetime(
    rng.integers(
        pd.Timestamp("1936-01-01").value // 10**9,
        pd.Timestamp("1986-12-31").value // 10**9,
        size=n_users,
    ),
    unit="s",
)

sex = rng.choice(["M", "F"], size=n_users)
areas = rng.integers(1, 7, size=n_users)  # 1–6 inclusive

population_df = pd.DataFrame({
    "USER_ID": user_ids,
    "BIRTHDAY": birthdays.strftime("%Y-%m-%d"),
    "SEX": sex,
    "AREA": areas,
})
population_df.to_csv(pop_path, index=False)

# --- Diagnosis dataset ---
n_records = 2000  # make it larger for more repetitions

# Restrict to 10% of possible codes = 100 codes
all_codes = [f"{i:03d}" for i in range(1000)]
selected_codes = rng.choice(all_codes, size=100, replace=False)

records = pd.DataFrame({
    "USER_ID": rng.choice(user_ids, size=n_records, replace=True),
    "DIAGNOSIS": rng.choice(selected_codes, size=n_records, replace=True),
    "RECORD_DATE": pd.to_datetime(
        rng.integers(
            pd.Timestamp("2000-01-01").value // 10**9,
            pd.Timestamp("2025-12-31").value // 10**9,
            size=n_records,
        ),
        unit="s",
    ).strftime("%Y-%m-%d"),
})
records.to_csv(diag_path, index=False)
