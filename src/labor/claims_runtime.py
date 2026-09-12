"""Compatibility gates for claims feature definitions and error distributions."""
from __future__ import annotations


def compatible_calibrators(calibrators):
    """Legacy errors from the old claims feature matrix cannot calibrate v1."""
    from labor.models.claims_model import FEATURE_VERSION
    result = dict(calibrators or {})
    claims = result.get('icsa')
    if claims is not None and getattr(claims, 'feature_version', None) != FEATURE_VERSION:
        result.pop('icsa')
    return result


def ensure_current_claims(model, frame, as_of, *, config=None, fit=None):
    """Return (safe model, repaired, warning); never return a legacy fit on failure.

    This function does not persist bundles. Callers persist successful repairs only.
    """
    from labor.models.claims_model import ClaimsModel, FEATURE_VERSION
    from labor.models.model_registry import build_target_configs
    from labor.training import fit_available
    if getattr(model, 'feature_version', None) == FEATURE_VERSION and getattr(model, 'model', None) is not None:
        return model, False, None
    replacement = ClaimsModel(config if config is not None else build_target_configs()['icsa'])
    try:
        success = (fit or fit_available)(replacement, frame, as_of=as_of)
    except Exception as exc:
        replacement.model = None
        return replacement, False, f'Claims model upgrade failed ({type(exc).__name__}); claims forecast withheld.'
    if success and getattr(replacement, 'model', None) is not None:
        return replacement, True, None
    replacement.model = None
    return replacement, False, 'Claims model upgrade failed; claims forecast withheld.'
