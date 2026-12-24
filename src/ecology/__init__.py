"""Ecological prior models grounded in Nilgiris MODIS, Open-Meteo, and species atlas tables."""

from src.ecology.prior import (
    MAX_ALLOWED_PRIOR_WEIGHT,
    THERMAL_GUARDRAIL_NOTE,
    EcologicalPriorModel,
    fit_ecological_prior,
)

__all__ = [
    "MAX_ALLOWED_PRIOR_WEIGHT",
    "THERMAL_GUARDRAIL_NOTE",
    "EcologicalPriorModel",
    "fit_ecological_prior",
]
