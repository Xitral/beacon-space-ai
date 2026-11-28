"""Shared feature-set definitions.

Centralised so that every experiment drops the same columns and the
"without risk" ablation cannot silently keep a risk proxy.
"""

from __future__ import annotations

import re

import pandas as pd


# Prefix for CDM-history (trend) features built in preprocess.py.
HISTORY_PREFIX = "hist_"

# Columns that directly encode, or are close deterministic proxies for, the
# CDM collision-probability estimate: the probability itself, its bounds,
# the miss vector that drives it, the Mahalanobis distance, and every
# covariance term (sigmas, correlations, determinants).
RISK_PROXY_EXACT = {
    "risk",
    "max_risk_estimate",
    "max_risk_scaling",
    "miss_distance",
    "mahalanobis_distance",
    "relative_position_r",
    "relative_position_t",
    "relative_position_n",
    "t_position_covariance_det",
    "c_position_covariance_det",
}

# t_sigma_r, c_sigma_tdot, ...
_SIGMA_PATTERN = re.compile(r"^[tc]_sigma_")
# Covariance correlation terms: t_ct_r, c_cndot_tdot, t_crdot_n, ...
_CORRELATION_PATTERN = re.compile(r"^[tc]_c(r|t|n)(dot)?_(r|t|n)(dot)?$")
# History features derived from risk proxies.
_HISTORY_PROXY_PATTERN = re.compile(
    r"^hist_(risk|max_risk|miss_distance|mahalanobis|cov|sigma)"
)


def is_risk_proxy(column: str) -> bool:
    return bool(
        column in RISK_PROXY_EXACT
        or _SIGMA_PATTERN.match(column)
        or _CORRELATION_PATTERN.match(column)
        or _HISTORY_PROXY_PATTERN.match(column)
    )


def drop_risk_proxies(columns: list[str]) -> list[str]:
    return [col for col in columns if not is_risk_proxy(col)]


def is_history_feature(column: str) -> bool:
    return column.startswith(HISTORY_PREFIX)


def without_history(columns: list[str]) -> list[str]:
    return [col for col in columns if not is_history_feature(col)]


def risk_proxy_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if is_risk_proxy(col)]
