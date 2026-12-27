from pathlib import Path

import numpy as np
import pytest

from cuneiform.checkpoints import check_labels, load_arrays
from scripts.prepare_compvis import prepare


def test_reject_unverified_source_before_decoding(tmp_path: Path) -> None:
    target = tmp_path / "artifacts"
    (tmp_path / "fpn_net_vF.pth").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare(target, tmp_path)
    assert not list(target.iterdir())


def test_reject_changed_files(tmp_path: Path) -> None:
    path = tmp_path / "lines.npz"
    np.savez(path, bogus=np.zeros(1))
    with pytest.raises(ValueError, match="тензоры"):
        load_arrays(path)
    labels = tmp_path / "mzl.json"
    labels.write_text("[]")
    with pytest.raises(ValueError, match="таблица"):
        check_labels(labels)
