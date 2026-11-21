"""IKADA — Kerberos event simulator.

Generates a synthetic Windows Security event log for a fictional
Active Directory domain (CORP.LOCAL) with 5 activity populations:

1. normal         - routine authentication              (Normal)
2. normal_rc4     - legitimate RC4 bursts               (Normal look-alike)
3. normal_fail    - forgotten-password failures         (Normal look-alike)
4. kerberoasting  - service-ticket hammering            (Suspicious)
5. spraying       - distributed auth failures           (Suspicious)

Look-alike populations intentionally overlap with the suspicious ones:
  - normal_rc4  : 8–15 services, all RC4  → overlaps kerberoasting on
                  unique_services and rc4_ratio, forcing the tree to also
                  use request_count to separate them.
  - normal_fail : 8–20 failures, 2–5 accounts → overlaps spraying on
                  failed_attempts, forcing the tree to also use
                  unique_accounts to separate them.

Without this overlap the tree learns two splits (accuracy 1.00) and your
export_text slide is a stump. With it you get a 3–4 level tree that
actually learned patterns.

The 10-IP pool is shared across all activities — this is what lets BFS
find cross-activity links at depth 3 (an IP node connects many activities).

Writes:
  data/events.csv               — all ~430 activities
  data/events_normal.csv        — populations 1+2+3
  data/events_kerberoasting.csv — population 4 only
  data/events_spraying.csv      — population 5 only

Deterministic (seed=42).
"""
from __future__ import annotations

import random
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SEED       = 42
DOMAIN     = "CORP.LOCAL"
DC         = "DC01"
BASE_TIME  = datetime(2026, 12, 1, 8, 0, 0)
DATA       = Path(__file__).resolve().parent.parent / "data"

USERS = [
    "alice", "bob", "charlie", "eve", "david", "frank", "grace", "henry",
    "iris", "jack", "kate", "leo", "mary", "nina", "oscar", "paul",
    "quinn", "rita", "sam",
]

SERVICES = [
    "svc_sql", "svc_hr", "svc_backup", "svc_dev", "svc_file",
    "svc_web", "svc_db", "svc_app", "svc_print", "svc_mail",
    "svc_git", "svc_ci", "svc_docker", "svc_k8s", "svc_monitor",
    "svc_log", "svc_auth", "svc_proxy", "svc_dns", "svc_ldap",
]

# Shared pool — critical for BFS cross-activity links at depth 3
IP_POOL = [f"192.168.1.{i}" for i in range(10, 20)]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rand_ip() -> str:
    return random.choice(IP_POOL)


def _rand_user() -> str:
    return random.choice(USERS)


def _ts(minute_offset: int) -> str:
    return (BASE_TIME + timedelta(minutes=minute_offset)).isoformat(timespec="seconds")


def _event(
    ts: str,
    event_id: int,
    username: str,
    source_ip: str,
    target_service: str | None,
    status: str,
    encryption_type: str | None,
    scenario_tag: str,
    activity_id: str,
) -> dict:
    return {
        "timestamp":       ts,
        "event_id":        event_id,
        "username":        username,
        "source_ip":       source_ip,
        "target_service":  target_service,
        "dc":              DC,           # always DC01 — used by graph_builder for DC: nodes
        "status":          status,
        "encryption_type": encryption_type,
        "scenario_tag":    scenario_tag,  # generator-only — dropped before ML
        "activity_id":     activity_id,
    }


# ---------------------------------------------------------------------------
# Population generators
# ---------------------------------------------------------------------------

def gen_normal(activity_id: str, base_minute: int) -> list[dict]:
    """
    1–5 requests, 1–2 services, 0–1 failures, AES encryption.
    Completely separated from both suspicious populations on all features —
    this is the clean baseline.
    """
    n_requests = random.randint(1, 5)
    services   = random.sample(SERVICES, random.randint(1, 2))
    user, ip   = _rand_user(), _rand_ip()
    enc        = random.choice(["AES128", "AES256"])
    n_failures = random.choices([0, 1], weights=[0.85, 0.15])[0]

    events = []
    for i in range(n_requests):
        ts = _ts(base_minute + i * 2 + random.randint(0, 1))
        if i < n_failures:
            events.append(_event(ts, 4771, user, ip, None, "failure",
                                 None, "normal", activity_id))
        else:
            events.append(_event(ts, 4769, user, ip, random.choice(services),
                                 "success", enc, "normal", activity_id))
    return events


def gen_normal_rc4(activity_id: str, base_minute: int) -> list[dict]:
    """
    6–15 requests, 8–15 services, all RC4 — legitimate RC4 burst.

    Intentional overlap with kerberoasting:
      unique_services : 8–15  (kerberoasting: 10–18)  → overlaps
      rc4_ratio       : 1.0   (kerberoasting: ~0.85)   → both high
    The tree CANNOT split on unique_services or rc4_ratio alone —
    it must also use request_count (6–15 vs 20–40) to separate them.
    That is what produces a 3–4 level tree instead of a stump.
    """
    n_requests = random.randint(10, 26)
    services   = random.sample(SERVICES, random.randint(6, 16))
    user, ip   = _rand_user(), _rand_ip()

    events = []
    for i in range(n_requests):
        ts = _ts(base_minute + i // 2 + random.randint(0, 1))
        events.append(_event(ts, 4769, user, ip, random.choice(services),
                             "success", "RC4", "normal_rc4", activity_id))
    return events


def gen_normal_fail(activity_id: str, base_minute: int) -> list[dict]:
    """
    8–20 failures, 2–5 accounts — forgotten passwords / account lockout.

    Intentional overlap with spraying:
      failed_attempts : 8–20   (spraying: 15–40)  → overlaps
      unique_accounts : 2–5    (spraying: 8–15)    → does NOT overlap
    The tree CANNOT split on failed_attempts alone — it must also use
    unique_accounts to tell "a few people forgot their password" (Normal)
    from "someone is spraying many accounts" (Suspicious).
    """
    n_failures  = random.randint(8, 25)
    n_accounts  = random.randint(2, 10)
    accounts    = random.sample(USERS, n_accounts)
    ip          = _rand_ip()

    events = []
    for i in range(n_failures):
        user = random.choice(accounts)
        ts   = _ts(base_minute + i * 2 + random.randint(0, 1))
        events.append(_event(ts, 4771, user, ip, None, "failure",
                             None, "normal_fail", activity_id))
    return events


def gen_kerberoasting(activity_id: str, base_minute: int) -> list[dict]:
    """
    20–40 requests, 10–18 services, RC4 ratio > 0.85, single account.
    High request volume + many services + RC4-heavy = Kerberoasting signature.
    """
    n_requests = random.randint(18, 40)
    n_services = random.randint(10, min(18, len(SERVICES)))
    services   = random.sample(SERVICES, n_services)
    user, ip   = _rand_user(), _rand_ip()

    events = []
    for i in range(n_requests):
        ts  = _ts(base_minute + i // 3 + random.randint(0, 1))
        enc = "RC4" if random.random() < 0.85 else random.choice(["AES128", "AES256"])
        events.append(_event(ts, 4769, user, ip, random.choice(services),
                             "success", enc, "kerberoasting", activity_id))
    return events


def gen_spraying(activity_id: str, base_minute: int) -> list[dict]:
    """
    15–40 failures, 8–15 distinct accounts, ≤3 attempts per account.
    Many accounts touched = password spraying signature.

    Uses Counter instead of list.count() to avoid O(n) per check.
    """
    n_requests  = random.randint(15, 40)
    # guarantee enough accounts so the ≤3 cap is reachable
    min_accounts = (n_requests + 2) // 3
    n_accounts   = min(max(min_accounts, random.randint(6, 15)), len(USERS))
    accounts     = random.sample(USERS, n_accounts)
    ip           = _rand_ip()

    plan: list[str] = []
    counts  = Counter()
    i       = 0
    while len(plan) < n_requests:
        acct = accounts[i % n_accounts]
        if counts[acct] < 3:
            plan.append(acct)
            counts[acct] += 1
        i += 1

    events = []
    for j, acct in enumerate(plan):
        ts = _ts(base_minute + j // 2)
        events.append(_event(ts, 4771, acct, ip, None, "failure",
                             None, "spraying", activity_id))
    return events


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

POPULATIONS: list[tuple[str, object, int]] = [
    ("normal",        gen_normal,        200),
    ("normal_rc4",    gen_normal_rc4,     55),
    ("normal_fail",   gen_normal_fail,    55),
    ("kerberoasting", gen_kerberoasting,  60),
    ("spraying",      gen_spraying,       60),
]


def generate_all() -> pd.DataFrame:
    random.seed(SEED)
    rows: list[dict] = []
    activity_num = 0

    for _tag, generator, count in POPULATIONS:
        for _ in range(count):
            activity_num += 1
            activity_id  = f"A{activity_num:04d}"
            base_minute  = random.randint(0, 60 * 24 * 30)
            rows.extend(generator(activity_id, base_minute))

    df = pd.DataFrame(rows)
    return df.sort_values(["activity_id", "timestamp"]).reset_index(drop=True)


def write_outputs(df: pd.DataFrame) -> None:
    DATA.mkdir(parents=True, exist_ok=True)

    df.to_csv(DATA / "events.csv", index=False)

    normal_tags = ["normal", "normal_rc4", "normal_fail"]
    df[df.scenario_tag.isin(normal_tags)].to_csv(
        DATA / "events_normal.csv", index=False)
    df[df.scenario_tag == "kerberoasting"].to_csv(
        DATA / "events_kerberoasting.csv", index=False)
    df[df.scenario_tag == "spraying"].to_csv(
        DATA / "events_spraying.csv", index=False)


def main() -> None:
    df = generate_all()
    write_outputs(df)

    n_activities = df["activity_id"].nunique()
    print(f"[+] Generated {len(df):,} events across {n_activities} activities")

    print("\n[+] Activities per scenario:")
    print(df.groupby("scenario_tag")["activity_id"].nunique().to_string())

    print("\n[+] Feature ranges (sanity check — look-alikes must overlap):")
    features = df.groupby(["activity_id", "scenario_tag"]).agg(
        unique_services  = ("target_service", "nunique"),
        failed_attempts  = ("status", lambda s: (s == "failure").sum()),
        rc4_ratio        = ("encryption_type", lambda s: (s == "RC4").mean()),
        unique_accounts  = ("username", "nunique"),
        request_count    = ("event_id", "count"),
    ).reset_index()

    summary = features.groupby("scenario_tag")[
        ["unique_services", "failed_attempts", "rc4_ratio",
         "unique_accounts", "request_count"]
    ].agg(["min", "max"])
    print(summary.to_string())

    print(f"\n[+] Files written to {DATA}/")


if __name__ == "__main__":
    main()