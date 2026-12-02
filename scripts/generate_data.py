"""
Synthetic data generator for UrbanRent marketplace.
UrbanRent is a fictional residential rental marketplace in Brazil.
All data is entirely synthetic and created for portfolio/analytical purposes.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import os

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

START_DATE = datetime(2023, 1, 1)
END_DATE   = datetime(2024, 6, 30)
N_LISTINGS    = 12_000
N_LANDLORDS   =  8_000
N_TENANTS     = 35_000

REGIONS = {
    "Sao Paulo - Centro":    {"demand_weight": 0.18, "avg_rent": 2800},
    "Sao Paulo - Zona Sul":  {"demand_weight": 0.14, "avg_rent": 2400},
    "Sao Paulo - Zona Leste":{"demand_weight": 0.09, "avg_rent": 1800},
    "Rio de Janeiro - Zona Sul": {"demand_weight": 0.12, "avg_rent": 3200},
    "Rio de Janeiro - Barra": {"demand_weight": 0.08, "avg_rent": 2900},
    "Belo Horizonte":        {"demand_weight": 0.07, "avg_rent": 2000},
    "Curitiba":              {"demand_weight": 0.07, "avg_rent": 1900},
    "Porto Alegre":          {"demand_weight": 0.06, "avg_rent": 1850},
    "Recife":                {"demand_weight": 0.05, "avg_rent": 1700},
    "Fortaleza":             {"demand_weight": 0.05, "avg_rent": 1650},
    "Brasilia":              {"demand_weight": 0.05, "avg_rent": 2600},
    "Salvador":              {"demand_weight": 0.04, "avg_rent": 1750},
}

CATEGORIES     = ["Apartment", "Studio", "House"]
CAT_WEIGHTS    = [0.60, 0.25, 0.15]
SUPPLY_CHANNELS = ["Organic", "Paid Search", "Referral", "Agent Partnership"]
DEMAND_CHANNELS = ["Organic", "Paid Search", "Social Media", "Referral", "Email"]

# Take rate varies by region and landlord segment
TAKE_RATE_BASE = 0.095  # 9.5% average


def rand_date(start, end):
    return start + timedelta(days=random.randint(0, (end - start).days))


def build_landlords():
    rows = []
    segs = np.random.choice(["Individual", "Small Portfolio", "Professional"],
                             size=N_LANDLORDS, p=[0.60, 0.30, 0.10])
    channels = np.random.choice(SUPPLY_CHANNELS, size=N_LANDLORDS,
                                p=[0.45, 0.25, 0.20, 0.10])
    # CAC varies by channel
    cac_map = {"Organic": 0, "Paid Search": 320, "Referral": 180, "Agent Partnership": 480}
    for i in range(N_LANDLORDS):
        reg = random.choices(list(REGIONS.keys()),
                             weights=[v["demand_weight"] for v in REGIONS.values()])[0]
        rows.append({
            "landlord_id":   f"LL{i+1:05d}",
            "segment":        segs[i],
            "region":         reg,
            "acq_channel":    channels[i],
            "cac":            cac_map[channels[i]] * np.random.uniform(0.7, 1.4),
            "join_date":      rand_date(START_DATE, END_DATE - timedelta(days=90)),
        })
    return pd.DataFrame(rows)


def build_listings(landlords):
    rows = []
    n_per_ll = np.random.choice([1, 2, 3], size=len(landlords), p=[0.70, 0.22, 0.08])
    listing_id = 1
    for _, ll in landlords.iterrows():
        for _ in range(n_per_ll[_ % len(n_per_ll)]):
            if listing_id > N_LISTINGS:
                break
            reg  = ll["region"]
            cat  = random.choices(CATEGORIES, weights=CAT_WEIGHTS)[0]
            base = REGIONS[reg]["avg_rent"]
            rent = round(base * np.random.uniform(0.70, 1.40), -1)
            list_date = ll["join_date"] + timedelta(days=random.randint(0, 14))
            if list_date > END_DATE:
                list_date = END_DATE - timedelta(days=1)
            rows.append({
                "listing_id":   f"LST{listing_id:06d}",
                "landlord_id":  ll["landlord_id"],
                "region":        reg,
                "category":      cat,
                "monthly_rent":  rent,
                "listing_date":  list_date,
                "segment":       ll["segment"],
            })
            listing_id += 1
            if listing_id > N_LISTINGS:
                break
    return pd.DataFrame(rows[:N_LISTINGS])


def build_tenants():
    rows = []
    channels = np.random.choice(DEMAND_CHANNELS, size=N_TENANTS,
                                p=[0.35, 0.28, 0.17, 0.12, 0.08])
    cac_map = {"Organic": 0, "Paid Search": 95, "Social Media": 75,
               "Referral": 55, "Email": 20}
    for i in range(N_TENANTS):
        reg = random.choices(list(REGIONS.keys()),
                             weights=[v["demand_weight"] for v in REGIONS.values()])[0]
        max_rent = REGIONS[reg]["avg_rent"] * np.random.uniform(0.60, 1.60)
        rows.append({
            "tenant_id":    f"TN{i+1:06d}",
            "region":        reg,
            "max_rent":      round(max_rent, -1),
            "acq_channel":   channels[i],
            "cac":           cac_map[channels[i]] * np.random.uniform(0.7, 1.4),
            "join_date":     rand_date(START_DATE, END_DATE - timedelta(days=30)),
        })
    return pd.DataFrame(rows)


def build_transactions(listings, tenants):
    """
    Simulate match process. Match probability depends on:
    - supply/demand ratio in region
    - rent vs tenant max_rent
    - days on market (time pressure)
    Inserted relationships: activation within 7 days strongly predicts match.
    """
    rows = []
    tx_id = 1

    region_tenants = tenants.groupby("region")

    for _, lst in listings.iterrows():
        reg = lst["region"]
        if reg not in region_tenants.groups:
            continue

        reg_demand = REGIONS[reg]["demand_weight"]
        # Base match probability — higher demand regions match more
        base_match_prob = 0.55 + reg_demand * 2.5
        base_match_prob = min(base_match_prob, 0.90)

        if np.random.random() > base_match_prob:
            continue

        # Time to match: log-normal, varies by region demand
        days_mean = max(5, 25 - reg_demand * 80)
        days_to_match = max(1, int(np.random.lognormal(np.log(days_mean), 0.6)))
        days_to_match = min(days_to_match, 180)

        match_date = lst["listing_date"] + timedelta(days=days_to_match)
        if match_date > END_DATE:
            continue

        # Pick a matching tenant
        eligible = region_tenants.get_group(reg)
        eligible = eligible[eligible["max_rent"] >= lst["monthly_rent"] * 0.90]
        eligible = eligible[eligible["join_date"] <= match_date]
        if eligible.empty:
            continue
        tenant = eligible.sample(1).iloc[0]

        # Take rate: Professional landlords negotiate lower rates
        if lst["segment"] == "Professional":
            take_rate = round(np.random.uniform(0.070, 0.085), 4)
        elif lst["segment"] == "Small Portfolio":
            take_rate = round(np.random.uniform(0.085, 0.100), 4)
        else:
            take_rate = round(np.random.uniform(0.095, 0.115), 4)

        platform_revenue = round(lst["monthly_rent"] * take_rate, 2)

        rows.append({
            "transaction_id":    f"TX{tx_id:07d}",
            "listing_id":        lst["listing_id"],
            "tenant_id":         tenant["tenant_id"],
            "landlord_id":       lst["landlord_id"],
            "region":            reg,
            "category":          lst["category"],
            "monthly_rent":      lst["monthly_rent"],
            "take_rate":         take_rate,
            "platform_revenue":  platform_revenue,
            "match_date":        match_date,
            "days_to_match":     days_to_match,
            "landlord_segment":  lst["segment"],
            "landlord_channel":  None,  # will merge later
            "tenant_channel":    tenant["acq_channel"],
            "tenant_cac":        round(tenant["cac"], 2),
        })
        tx_id += 1

    df = pd.DataFrame(rows)
    # Merge landlord channel
    ll_channel = listings[["listing_id", "landlord_id"]].copy()
    # landlord channel from landlords — but we don't have it here directly
    # we'll merge from landlords file at notebook level
    return df


def main():
    out = "C:/Users/bruno.m.cortereal/Desktop/marketplace-liquidity-economics/data/synthetic"
    os.makedirs(out, exist_ok=True)

    print("Building landlords...")
    landlords = build_landlords()
    landlords.to_csv(f"{out}/landlords.csv", index=False)
    print(f"  {len(landlords):,} landlords")

    print("Building listings...")
    listings = build_listings(landlords)
    listings.to_csv(f"{out}/listings.csv", index=False)
    print(f"  {len(listings):,} listings")

    print("Building tenants...")
    tenants = build_tenants()
    tenants.to_csv(f"{out}/tenants.csv", index=False)
    print(f"  {len(tenants):,} tenants")

    print("Building transactions...")
    transactions = build_transactions(listings, tenants)
    # Merge landlord acq_channel
    transactions = transactions.merge(
        landlords[["landlord_id", "acq_channel", "cac"]].rename(
            columns={"acq_channel": "landlord_channel", "cac": "landlord_cac"}),
        on="landlord_id", how="left"
    )
    transactions.to_csv(f"{out}/transactions.csv", index=False)
    print(f"  {len(transactions):,} transactions")

    match_rate = len(transactions) / len(listings) * 100
    gmv = transactions["monthly_rent"].sum()
    rev = transactions["platform_revenue"].sum()
    print(f"\nSummary:")
    print(f"  Match rate:        {match_rate:.1f}%")
    print(f"  Total GMV:         R${gmv:,.0f}")
    print(f"  Platform revenue:  R${rev:,.0f}")
    print(f"  Avg take rate:     {transactions['take_rate'].mean()*100:.2f}%")
    print(f"  Avg days to match: {transactions['days_to_match'].mean():.1f} days")
    print("\nDone. Data saved to data/synthetic/")


if __name__ == "__main__":
    main()
