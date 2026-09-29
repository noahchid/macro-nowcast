"""
transforms.py — YoY/MoM Computation + Residual Series
======================================================
"""

import pandas as pd
import numpy as np

# Columns that should NOT get YoY/MoM transforms (they are already rates/expectations)
SKIP_TRANSFORM = {
    "exp_cleveland_1y", "exp_michigan", "unrate", "jolts_quits_rt",
    "breakeven_5y", "breakeven_10y", "fwd_5y5y",
}

# Columns ending with these suffixes are already derived
DERIVED_SUFFIXES = ("_yoy", "_mom")


def compute_yoy_mom(df: pd.DataFrame) -> pd.DataFrame:
    """
    For every level column in df, compute YoY (12-month pct_change * 100)
    and MoM (1-month pct_change * 100).  Skips columns in SKIP_TRANSFORM
    and columns that are already derived.
    """
    from inflation.data.calendar import monthly_frame
    df = monthly_frame(df)
    level_cols = [
        c for c in df.columns
        if c not in SKIP_TRANSFORM
        and not any(c.endswith(s) for s in DERIVED_SUFFIXES)
    ]

    for col in level_cols:
        yoy_col = f"{col}_yoy"
        mom_col = f"{col}_mom"
        if yoy_col not in df.columns:
            df[yoy_col] = df[col].pct_change(12, fill_method=None) * 100
        if mom_col not in df.columns:
            df[mom_col] = df[col].pct_change(1, fill_method=None) * 100

    return df


def compute_residual_yoy(
    df: pd.DataFrame,
    parent_col: str,
    parent_weight: float,
    sibling_cols: list[str],
    sibling_weights: list[float],
    residual_weight: float,
) -> pd.Series:
    """
    Compute a residual YoY series:
        residual_yoy = (parent_wt * parent_yoy - sum(sib_wt * sib_yoy)) / residual_wt

    This matches the pattern used for supercore in the original code:
        supercore_yoy = (CORE_WT * core_cpi_yoy - SHELTER_WT * shelter_yoy) / SC_WT
    """
    parent_yoy = f"{parent_col}_yoy"
    if parent_yoy not in df.columns:
        return pd.Series(np.nan, index=df.index)

    numerator = parent_weight * df[parent_yoy]
    for col, wt in zip(sibling_cols, sibling_weights):
        col_yoy = f"{col}_yoy" if not col.endswith("_yoy") else col
        if col_yoy in df.columns:
            numerator = numerator - wt * df[col_yoy]
        else:
            return pd.Series(np.nan, index=df.index)

    if residual_weight == 0:
        return pd.Series(np.nan, index=df.index)

    return numerator / residual_weight


def compute_all_residuals(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Walk the config items, compute any residual series, and add them to df.

    Handles two types of residuals:
      1. Simple: parent - siblings  (e.g., other_shelter = shelter - OER - rent)
      2. From-core: derived from core_cpi minus all named items in the same
         broad category (e.g., other_core_goods = implied core_goods - named goods)
    """
    if config.get("meta", {}).get("residual_policy") == "explicit_partition_v1":
        from inflation.data.partitions import compute_partition_residuals
        return compute_partition_residuals(df, config)

    items = config.get("items", {})
    # Derived residuals are always rebuilt from their sources: an existing column
    # may carry a blank appended tail or values from before a source revision.
    derived = [item.get("target_col") for item in items.values() if item.get("fred_id") == "residual"]
    df = df.drop(columns=[c for c in derived if c], errors="ignore")

    # ── Pass 1: Simple residuals (have explicit parent/sibling specs) ──────
    for key, item in items.items():
        if item.get("fred_id") != "residual":
            continue

        target_col = item.get("target_col", "")
        if target_col in df.columns and df[target_col].notna().any():
            continue

        residual_spec = item.get("residual", {})
        siblings = residual_spec.get("siblings", [])
        parent_col = residual_spec.get("parent", "")

        if not siblings or not parent_col:
            continue  # handled in pass 2

        parent_weight = residual_spec.get("parent_weight", 0)
        sibling_cols = [s["col"] for s in siblings]
        sibling_weights = [s["weight"] for s in siblings]
        residual_weight = item.get("weight", 0)

        series = compute_residual_yoy(
            df, parent_col, parent_weight,
            sibling_cols, sibling_weights, residual_weight,
        )
        df[target_col] = series

    # ── Pass 2: Complex residuals (from_core / from groups) ────────────────
    # These are items whose target series must be backed out from
    # aggregate CPI measures and the named sibling items in the same group.
    #
    # Strategy: for each residual group item, compute:
    #   residual = (group_total_weight * group_total_yoy
    #               - sum(sibling_weight * sibling_yoy)) / residual_weight
    #
    # Group totals are derived from core_cpi and headline CPI:
    #   core_cpi = shelter + supercore_services + core_goods
    #   headline = core_cpi + food + energy
    #
    # So:
    #   core_goods_total_yoy = (core_wt * core_yoy - shelter_wt * shelter_yoy
    #                           - svc_wt * supercore_svc_yoy) / goods_wt
    #   supercore_svc_yoy = (core_wt * core_yoy - shelter_wt * shelter_yoy
    #                        - goods_wt * core_goods_yoy) / svc_wt
    #   ... but this is circular if we don't know goods_yoy or svc_yoy.
    #
    # Pragmatic approach: compute the "supercore" aggregate (core ex shelter)
    # from known series, then split further.

    # Build group weight sums from config
    groups = config.get("groups", {})
    group_weights = {}
    for gname, gkeys in groups.items():
        group_weights[gname] = sum(
            items[k].get("weight", 0) for k in gkeys if k in items
        )

    shelter_wt = group_weights.get("shelter", 0.362)
    svc_wt = group_weights.get("supercore_services", 0.260)
    goods_wt = group_weights.get("core_goods", 0.175)
    food_wt = group_weights.get("food", 0.140)
    energy_wt = group_weights.get("energy", 0.070)
    core_wt = shelter_wt + svc_wt + goods_wt  # core = shelter + services + goods

    # Compute "supercore" (core ex shelter) — matches original code's approach
    if "core_cpi_yoy" in df.columns and "cpi_shelter_yoy" in df.columns:
        sc_wt = core_wt - shelter_wt  # services + goods combined
        df["_supercore_yoy"] = (
            core_wt * df["core_cpi_yoy"] - shelter_wt * df["cpi_shelter_yoy"]
        ) / sc_wt

    # --- other_core_goods: core_goods_total - named goods ---
    # First derive core_goods_total from supercore minus named services
    _compute_group_residual(
        df, items, groups, "core_goods", "other_core_goods_yoy",
        core_wt, shelter_wt, svc_wt, goods_wt,
    )

    # --- mv_insurance: transport_services_total - airfares (roughly) ---
    # MV insurance is the biggest piece of transport_services minus airfares.
    # Derive as: transport_svc_implied - airfares
    _compute_transport_residual(df, items)

    # --- other_services: supercore_services_total - all named services ---
    _compute_group_residual(
        df, items, groups, "supercore_services", "other_services_yoy",
        core_wt, shelter_wt, svc_wt, goods_wt,
    )

    return df


def _compute_group_residual(
    df: pd.DataFrame,
    items: dict,
    groups: dict,
    group_name: str,
    target_col: str,
    core_wt: float,
    shelter_wt: float,
    svc_wt: float,
    goods_wt: float,
):
    """
    Compute a residual item within a group.

    For core_goods group:
      core_goods_yoy = (core_wt * core_cpi_yoy - shelter_wt * shelter_yoy
                        - sum(named_services_wt * named_services_yoy)) / goods_wt
      Then: other_goods = (goods_wt * core_goods_yoy - named_goods) / other_wt

    For supercore_services group: similar logic.
    """
    if target_col in df.columns and df[target_col].notna().any():
        return

    group_keys = groups.get(group_name, [])
    if not group_keys:
        return

    # Find the residual item's weight
    residual_key = None
    for k in group_keys:
        item = items.get(k, {})
        if item.get("target_col") == target_col:
            residual_key = k
            break

    if residual_key is None:
        return

    residual_weight = items[residual_key].get("weight", 0)
    if residual_weight == 0:
        return

    group_total_wt = sum(items[k].get("weight", 0) for k in group_keys if k in items)

    # We need the group total YoY. Derive from core CPI:
    # For core_goods: core_goods_total = core - shelter - services
    # For services: services_total = core - shelter - goods
    # Problem: circular if both are unknown. But we can use _supercore_yoy
    # (core ex shelter) and then subtract the OTHER group's named items.

    if "_supercore_yoy" not in df.columns:
        return

    # Supercore = services + goods combined.
    # If we're computing goods residual: goods_total = supercore - named_services
    # If we're computing services residual: services_total = supercore - named_goods

    if group_name == "core_goods":
        # goods_total_yoy = (sc_wt * sc_yoy - named_svc * named_svc_yoy) / goods_wt
        other_group = "supercore_services"
    elif group_name == "supercore_services":
        other_group = "core_goods"
    else:
        return

    sc_wt = svc_wt + goods_wt

    # Sum named items from the OTHER group (these are known from FRED)
    other_keys = groups.get(other_group, [])
    other_named_sum = pd.Series(0.0, index=df.index)
    other_named_wt = 0.0
    for k in other_keys:
        item = items.get(k, {})
        tcol = item.get("target_col", "")
        wt = item.get("weight", 0)
        if tcol in df.columns:
            other_named_sum = other_named_sum + wt * df[tcol]
            other_named_wt += wt

    # Group total YoY = (sc_wt * supercore_yoy - other_named) / group_total_wt
    group_total_yoy = (sc_wt * df["_supercore_yoy"] - other_named_sum) / group_total_wt

    # Now: residual = (group_total_wt * group_total_yoy - named_items_in_group) / residual_wt
    named_sum = pd.Series(0.0, index=df.index)
    for k in group_keys:
        if k == residual_key:
            continue
        item = items.get(k, {})
        tcol = item.get("target_col", "")
        wt = item.get("weight", 0)
        if tcol in df.columns:
            named_sum = named_sum + wt * df[tcol]

    df[target_col] = (group_total_wt * group_total_yoy - named_sum) / residual_weight


def _compute_transport_residual(df: pd.DataFrame, items: dict):
    """
    Compute motor vehicle insurance as residual:
      mv_insurance ≈ (transport_svc_wt * transport_svc_yoy
                      - airfares_wt * airfares_yoy) / mv_ins_wt

    This is approximate since transport_services includes other items
    beyond just airfares + insurance, but captures the main dynamics.
    """
    target_col = "cpi_mv_insurance_yoy"
    if target_col in df.columns and df[target_col].notna().any():
        return

    transport = items.get("transport_services", {})
    airfares = items.get("airfares", {})
    mv_ins = items.get("mv_insurance", {})

    t_col = transport.get("target_col", "")
    a_col = airfares.get("target_col", "")
    t_wt = transport.get("weight", 0)
    a_wt = airfares.get("weight", 0)
    mv_wt = mv_ins.get("weight", 0)

    if t_col not in df.columns or a_col not in df.columns or mv_wt == 0:
        return

    # transport_svc encompasses airfares + MV insurance + other transport
    # Approximate: mv_insurance ≈ (transport_total - airfares_contribution) / mv_wt
    # More precisely: t_wt * t_yoy = a_wt * a_yoy + mv_wt * mv_yoy + other
    # We ignore "other" (small) so: mv_yoy ≈ (t_wt * t_yoy - a_wt * a_yoy) / mv_wt
    df[target_col] = (t_wt * df[t_col] - a_wt * df[a_col]) / mv_wt
