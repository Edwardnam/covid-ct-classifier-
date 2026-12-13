"""Fast smoke tests on synthetic images: no dataset or GPU needed."""
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from covidct.data import CTSliceDataset, build_transforms, index_images, make_splits
from covidct.gradcam import GradCAM
from covidct.metrics import binary_metrics
from covidct.models import build_model, gradcam_target_layer


@pytest.fixture
def fake_dataset(tmp_path):
    rng = np.random.default_rng(0)
    for cls in ("COVID", "non-COVID"):
        d = tmp_path / cls
        d.mkdir()
        for i in range(20):
            arr = rng.integers(0, 255, (64, 64), dtype=np.uint8)
            Image.fromarray(arr).save(d / f"p{i // 4}_{i}.png")  # 5 "patients" x 4 slices per class
    return tmp_path


def test_index_and_split_has_no_group_leak(fake_dataset):
    df = make_splits(index_images(fake_dataset), test_size=0.2, val_size=0.2)
    assert set(df["split"]) == {"train", "val", "test"}
    assert (df.groupby("group")["split"].nunique() == 1).all()
    assert len(df) == 40


def test_dataset_shapes(fake_dataset):
    df = index_images(fake_dataset)
    ds = CTSliceDataset(df, build_transforms(224, train=True))
    x, y = ds[0]
    assert x.shape == (3, 224, 224)
    assert y.item() in (0, 1)


@pytest.mark.parametrize("name", ["simple_cnn", "resnet50", "efficientnet_b0"])
def test_models_forward_and_gradcam(name):
    model = build_model(name, pretrained=False)
    x = torch.randn(1, 3, 224, 224)
    assert model(x).shape == (1, 2)
    cam, pred, probs = GradCAM(model, gradcam_target_layer(model, name))(x)
    assert cam.shape == (224, 224)
    assert 0.0 <= cam.min() and cam.max() <= 1.0
    assert pred in (0, 1) and np.isclose(probs.sum(), 1.0, atol=1e-5)


def test_binary_metrics():
    m = binary_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])
    assert m["tp"] == 1 and m["tn"] == 1 and m["fp"] == 1 and m["fn"] == 1
    assert m["sensitivity"] == 0.5 and m["specificity"] == 0.5
    assert m["roc_auc"] == 0.75


def test_threshold_for_sensitivity_meets_target():
    from covidct.threshold import threshold_for_sensitivity
    y = np.array([1] * 10 + [0] * 10)
    p = np.concatenate([np.linspace(0.05, 0.95, 10), np.linspace(0.0, 0.4, 10)])
    t = threshold_for_sensitivity(y, p, 0.9)
    assert binary_metrics(y, p, t)["sensitivity"] >= 0.9
    assert t > 0.05  # highest threshold that still meets the target, not simply 0


def test_onnx_export_matches_pytorch(tmp_path):
    pytest.importorskip("onnxruntime")
    from covidct.export_onnx import export
    model = build_model("efficientnet_b0", pretrained=False)
    cfg = {"model": {"name": "efficientnet_b0", "dropout": 0.3}, "data": {"image_size": 224}}
    ckpt = tmp_path / "best.pt"
    torch.save({"model_name": "efficientnet_b0", "state_dict": model.state_dict(), "config": cfg}, ckpt)
    out = export(str(ckpt), str(tmp_path / "web" / "model.onnx"))  # asserts parity internally
    assert out.exists() and (tmp_path / "web" / "threshold.json").exists()


def test_multiclass_metrics_and_patient_aggregation():
    from covidct.metrics import aggregate_by_patient, multiclass_metrics
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([[.8, .1, .1], [.6, .3, .1], [.2, .7, .1], [.1, .3, .6], [.1, .1, .8], [.2, .2, .6]])
    m = multiclass_metrics(y, p, ["N", "P", "C"])
    assert m["confusion_matrix"] == [[2, 0, 0], [0, 1, 1], [0, 0, 2]]
    assert m["per_class"]["P"]["sensitivity"] == 0.5 and m["per_class"]["C"]["specificity"] == 0.75
    yp, pp = aggregate_by_patient(y, p, ["a", "a", "b", "b", "c", "c"])
    assert list(yp) == [0, 1, 2] and pp.shape == (3, 3)
    assert np.allclose(pp[1], [.15, .5, .35])


def test_three_class_model_shapes():
    model = build_model("efficientnet_b0", pretrained=False, num_classes=3)
    assert model(torch.randn(2, 3, 224, 224)).shape == (2, 3)
