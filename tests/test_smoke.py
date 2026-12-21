"""Smoke tests: CPU-only, no downloads, no data files.

Run with:  python tests/test_smoke.py   (or: python -m pytest tests/)
"""

from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from src.data import NiftiSliceDataset, train_val_split
from src.evaluate import add_synthetic_blob
from src.model import BrainAutoencoder, anomaly_scores, reconstruction_error_map


def test_forward():
    model = BrainAutoencoder(input_size=64)
    x = torch.randn(2, 1, 64, 64)
    y = model(x)
    assert y.shape == x.shape, f"shape mismatch: {y.shape} vs {x.shape}"
    assert bool(((y >= 0) & (y <= 1)).all()), "sigmoid output out of [0, 1]"


def test_error_map():
    x = torch.randn(2, 1, 32, 32)
    err = reconstruction_error_map(x, x)
    assert err.shape == (2, 1, 32, 32)
    assert float(err.max()) == 0.0, "identical inputs must give zero error"
    scores = anomaly_scores(err)
    assert scores.shape == (2,)
    assert float(scores.max()) == 0.0


def test_error_map_rejects_mismatched_shapes():
    # Broadcasting used to silently compare a batch of slices against a
    # single reconstruction (or a 3-channel input against a 1-channel
    # one), yielding plausible-looking but wrong anomaly scores, and a
    # 3D input returned a malformed (B, 1, W) map. All must fail loudly.
    bad_pairs = (
        (torch.randn(4, 1, 8, 8), torch.randn(1, 1, 8, 8)),   # batch
        (torch.randn(2, 3, 8, 8), torch.randn(2, 1, 8, 8)),   # channels
        (torch.randn(2, 1, 8, 8), torch.randn(2, 1, 8, 16)),  # width
        (torch.randn(2, 8, 8), torch.randn(2, 8, 8)),         # not 4D
    )
    for x, x_hat in bad_pairs:
        try:
            reconstruction_error_map(x, x_hat)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"shapes {tuple(x.shape)} vs {tuple(x_hat.shape)} "
                "must raise ValueError"
            )
    x = torch.randn(2, 1, 8, 8)
    assert reconstruction_error_map(x, x).shape == (2, 1, 8, 8)


def test_train_step():
    model = BrainAutoencoder(input_size=64)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    x = torch.randn(4, 1, 64, 64)
    opt.zero_grad()
    loss = loss_fn(model(x), x)
    loss.backward()
    opt.step()
    assert loss.item() > 0, "loss must be positive"


def test_anomaly_scores_nonzero():
    # per-slice means of a known error map: 1.0 everywhere -> 1.0, 4.0 -> 4.0
    err = torch.stack([torch.ones(1, 4, 4), torch.full((1, 4, 4), 4.0)])
    scores = anomaly_scores(err)
    assert scores.shape == (2,), f"unexpected scores shape {scores.shape}"
    assert torch.allclose(scores, torch.tensor([1.0, 4.0])), f"scores {scores}"


class _TinyDataset(Dataset):
    """Minimal stand-in dataset for testing train_val_split."""

    def __init__(self, n: int):
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.tensor([idx])


def test_train_val_split_deterministic():
    ds = _TinyDataset(10)
    train1, val1 = train_val_split(ds, val_fraction=0.3, seed=0)
    train2, val2 = train_val_split(ds, val_fraction=0.3, seed=0)
    assert train1.indices == train2.indices, "split must be seed-deterministic"
    assert val1.indices == val2.indices, "split must be seed-deterministic"
    assert set(train1.indices) | set(val1.indices) == set(range(10)), \
        "split must cover every sample"
    assert not (set(train1.indices) & set(val1.indices)), \
        "train and val must be disjoint"


def test_brain_autoencoder_input_size_validation():
    try:
        BrainAutoencoder(input_size=60)
    except ValueError:
        pass
    else:
        raise AssertionError("input_size=60 (not divisible by 8) must raise ValueError")
    BrainAutoencoder(input_size=64)  # must not raise


def test_brain_autoencoder_rejects_invalid_constructor_args():
    # in_channels=0 used to surface only later as a cryptic RuntimeError
    # inside Conv2d; bottleneck_dim=0 silently built a model whose
    # bottleneck is empty (zero-element tensors) and can never learn;
    # input_size=-8 passed the divisibility check and failed later with a
    # confusing message about -8x-8 inputs. All must fail loudly here.
    for kwargs in (
        {"in_channels": 0},
        {"in_channels": -1},
        {"bottleneck_dim": 0},
        {"bottleneck_dim": -4},
        {"input_size": -8},
        {"input_size": 0},
    ):
        try:
            BrainAutoencoder(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{kwargs} must raise ValueError")
    BrainAutoencoder()  # defaults must still construct


def test_forward_rejects_mismatched_slice_size():
    # A 64-model fed 32x32 (or non-square) slices used to silently return
    # 64x64 reconstructions, surfacing only later as a cryptic broadcast
    # error in the error map / loss. It must fail loudly at the source.
    model = BrainAutoencoder(input_size=64)
    for bad_shape in ((2, 1, 32, 32), (2, 1, 64, 32), (2, 1, 128, 128)):
        try:
            model(torch.randn(*bad_shape))
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"input shape {bad_shape} must raise ValueError for a 64-model"
            )
    assert model(torch.randn(2, 1, 64, 64)).shape == (2, 1, 64, 64)


def test_nifti_dataset(tmp_path: Path):
    rng = np.random.default_rng(0)
    vol = rng.normal(size=(32, 32, 10)).astype(np.float32)
    path = tmp_path / "vol.nii.gz"
    nib.save(nib.Nifti1Image(vol, np.eye(4)), str(path))

    ds = NiftiSliceDataset(str(path), axis=2)
    assert len(ds) == 10, f"expected 10 slices, got {len(ds)}"
    s = ds[0]
    assert s.shape == (1, 32, 32), f"unexpected slice shape {s.shape}"
    # z-score normalization: whole-volume mean ~0
    assert abs(float(ds.slices.mean())) < 1e-4

    train_ds, val_ds = train_val_split(ds, val_fraction=0.2, seed=0)
    assert len(train_ds) + len(val_ds) == 10


def test_nifti_dataset_rejects_4d_volume(tmp_path: Path):
    # A 4D volume (e.g. fMRI time series) must fail loudly instead of
    # silently producing 5D "slices" that break the model downstream.
    rng = np.random.default_rng(0)
    vol = rng.normal(size=(16, 16, 8, 4)).astype(np.float32)
    path = tmp_path / "vol4d.nii.gz"
    nib.save(nib.Nifti1Image(vol, np.eye(4)), str(path))
    try:
        NiftiSliceDataset(str(path))
    except ValueError:
        pass
    else:
        raise AssertionError("4D volume must raise ValueError")


def test_nifti_dataset_rejects_bad_axis(tmp_path: Path):
    rng = np.random.default_rng(0)
    vol = rng.normal(size=(16, 16, 8)).astype(np.float32)
    path = tmp_path / "vol.nii.gz"
    nib.save(nib.Nifti1Image(vol, np.eye(4)), str(path))
    try:
        NiftiSliceDataset(str(path), axis=3)
    except ValueError:
        pass
    else:
        raise AssertionError("axis=3 must raise ValueError")
    ds = NiftiSliceDataset(str(path), axis=-1)  # negative axis is valid
    assert len(ds) == 8


def test_nifti_dataset_rejects_nonfinite_voxels(tmp_path: Path):
    # One NaN/Inf voxel used to poison the per-volume mean/std, turning
    # every slice (and then the training loss) NaN with no error at all.
    # It must fail loudly at load time instead.
    rng = np.random.default_rng(0)
    for name, bad in (("nan", np.nan), ("inf", np.inf)):
        vol = rng.normal(size=(16, 16, 8)).astype(np.float32)
        vol[0, 0, 0] = bad
        path = tmp_path / f"vol_{name}.nii.gz"
        nib.save(nib.Nifti1Image(vol, np.eye(4)), str(path))
        try:
            NiftiSliceDataset(str(path))
        except ValueError:
            pass
        else:
            raise AssertionError(f"{name} voxel must raise ValueError")


def test_add_synthetic_blob_stays_inside_slice():
    rng = np.random.default_rng(0)
    clean = np.zeros((1, 32, 32), dtype=np.float32)
    corrupted = add_synthetic_blob(clean, rng, radius=6, intensity=3.0)
    assert corrupted.shape == clean.shape
    assert (corrupted >= clean).all(), "blob must only brighten pixels"
    assert float(corrupted.max()) == 3.0, "blob peak must equal intensity"
    # a radius-6 disk centred >= 6px from the edge cannot touch a corner
    assert float(corrupted[0, 0, 0]) == 0.0
    assert float(corrupted[0, -1, -1]) == 0.0


def test_add_synthetic_blob_rejects_oversized_radius():
    rng = np.random.default_rng(0)
    clean = np.zeros((1, 32, 32), dtype=np.float32)
    try:
        add_synthetic_blob(clean, rng, radius=16)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "radius 16 in a 32x32 slice must raise ValueError"
        )


def test_add_synthetic_blob_rejects_nonpositive_intensity():
    # A negative intensity silently darkened the slice instead of adding
    # the bright disk the docstring promises, and intensity 0 was a no-op
    # blob. Both must fail loudly.
    rng = np.random.default_rng(0)
    clean = np.zeros((1, 32, 32), dtype=np.float32)
    for bad in (0.0, -3.0):
        try:
            add_synthetic_blob(clean, rng, radius=6, intensity=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"intensity {bad} must raise ValueError")
    add_synthetic_blob(clean, rng, radius=6, intensity=3.0)  # must not raise


def test_quickstart_example_end_to_end(tmp_path: Path):
    # The README quickstart runs examples/quickstart.py as a script, which
    # used to die immediately with ModuleNotFoundError: No module named
    # 'src' — the script's own directory (examples/) lands on sys.path,
    # not the repo root, and the train/evaluate subprocess paths were
    # relative to the caller's cwd. Run it as documented (from an
    # unrelated cwd, on a tiny synthetic volume) and check the anomaly
    # map lands.
    rng = np.random.default_rng(0)
    vol = rng.normal(size=(16, 16, 20)).astype(np.float32)
    data = tmp_path / "healthy.nii.gz"
    nib.save(nib.Nifti1Image(vol, np.eye(4)), str(data))
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run(
        [sys.executable, str(root / "examples" / "quickstart.py"), str(data)],
        cwd=tmp_path, capture_output=True, text=True, timeout=300,
    )
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "runs" / "quickstart" / "anomaly_map.png").exists()


if __name__ == "__main__":
    test_forward()
    test_error_map()
    test_train_step()
    with tempfile.TemporaryDirectory() as d:
        test_nifti_dataset(Path(d))
    print("All smoke tests passed.")
