"""signal.py — MacroSignal Schema"""
import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path


def _json_safe(value):
    """Recursively convert non-finite floats (NaN/Inf) to None so the emitted
    JSON is strict-RFC-8259 valid (json.dumps(allow_nan=False) would otherwise
    raise, and allow_nan=True writes the invalid `NaN`/`Infinity` tokens that
    break downstream strict parsers such as JS JSON.parse / jq)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value

@dataclass
class MacroSignal:
    schema_version: str
    system: str
    date: str
    target_period: str
    point_estimate: float
    ci_lower: float
    ci_upper: float
    probabilities: dict = field(default_factory=dict)
    news: list = field(default_factory=list)
    components: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(_json_safe(asdict(self)), indent=2, allow_nan=False)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())

    @classmethod
    def from_dict(cls, d: dict) -> "MacroSignal":
        return cls(**d)

    @classmethod
    def from_json(cls, path: Path) -> "MacroSignal":
        data = json.loads(path.read_text())
        return cls.from_dict(data)
