"""signal.py — MacroSignal Schema"""
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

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
        return json.dumps(asdict(self), indent=2)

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
