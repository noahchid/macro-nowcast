import pytest
from shared.model_io import save_models, load_models


def test_save_roundtrip_and_failed_pickle_preserves_last_good_bundle(tmp_path):
    path=tmp_path/'models.pkl';save_models({'version':1},path);before=path.read_bytes()
    with pytest.raises(Exception):save_models({'unpicklable':lambda:None},path)
    assert path.read_bytes()==before and load_models(path)=={'version':1}
    assert not list(tmp_path.glob('*.tmp'))
    save_models({'version':2},path);assert load_models(path)=={'version':2}


def test_failed_atomic_replace_preserves_old_model(tmp_path,monkeypatch):
    path=tmp_path/'models.pkl';save_models({'version':1},path);before=path.read_bytes()
    def fail(*args):raise OSError('replace failed')
    monkeypatch.setattr('shared.model_io.os.replace',fail)
    with pytest.raises(OSError):save_models({'version':2},path)
    assert path.read_bytes()==before and not list(tmp_path.glob('*.tmp'))


def test_failed_first_save_leaves_no_partial_cold_start_artifact(tmp_path):
    path=tmp_path/'new/models.pkl'
    with pytest.raises(Exception):save_models({'unpicklable':lambda:None},path)
    assert not path.exists() and not list(path.parent.iterdir())
