"""Release-desk event records: one JSON file per event under data/desk/{kind}/.

Records hold Nasdaq consensus, so they stay out of git (see
scripts/private_data_paths.txt). A preview freezes at the release time; a review
stays open for seven days or until nothing is pending.
"""
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from shared.paths import ROOT

DESK_DIR: Path = ROOT / 'data' / 'desk'
ET = ZoneInfo('America/New_York')
REVIEW_WINDOW = timedelta(days=7)


def _path(kind: str, event_id: str, root: Path) -> Path:
    return root / kind / f'{event_id}.json'


def load_record(kind: str, event_id: str, root: Path = DESK_DIR) -> dict | None:
    try:
        return json.loads(_path(kind, event_id, root).read_text())
    except (OSError, ValueError):
        return None


def save_record(record: dict, root: Path = DESK_DIR) -> Path:
    path = _path(record['kind'], record['event_id'], root)
    text = json.dumps(record, indent=2, sort_keys=True, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)
    return path


def load_all(root: Path = DESK_DIR) -> list[dict]:
    out = []
    for path in sorted(root.glob('*/*.json')):
        try:
            out.append(json.loads(path.read_text()))
        except (OSError, ValueError):
            continue
    return out


def new_record(kind: str, event_id: str, title: str, reference: str, release_at: datetime) -> dict:
    return {'schema_version': 1, 'kind': kind, 'event_id': event_id, 'title': title,
            'reference': reference, 'release_at': release_at.isoformat(),
            'preview': None, 'review': None}


def _release_at(record: dict) -> datetime:
    return datetime.fromisoformat(record['release_at'])


def _et_date(iso: str):
    return datetime.fromisoformat(iso).astimezone(ET).date()


def merge_preview(record: dict, preview: dict, now: datetime) -> dict:
    if now >= _release_at(record):
        return record
    as_of = now.isoformat()
    record['preview'] = preview | {'as_of': as_of}
    day = now.astimezone(ET).date()
    history = [h for h in record.get('preview_history', []) if _et_date(h['as_of']) != day]
    history.append({'as_of': as_of, **preview['snapshot']})
    record['preview_history'] = history
    return record


def merge_review(record: dict, review: dict, now: datetime) -> dict:
    release_at = _release_at(record)
    if now < release_at or now > release_at + REVIEW_WINDOW:
        return record
    existing = record.get('review')
    if existing is not None and 'pending' in existing and not existing['pending']:
        return record
    record['review'] = review | {'updated_at': now.isoformat()}
    return record
