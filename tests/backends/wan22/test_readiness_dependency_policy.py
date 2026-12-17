from __future__ import annotations

import pytest

from solar.backends.wan22.runtime import readiness


def test_normal_training_probe_does_not_require_inference_diffusers(monkeypatch) -> None:
    monkeypatch.setattr(readiness.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(
        readiness.metadata,
        "version",
        lambda distribution: "0.38.0" if distribution == "diffusers" else "1.0",
    )

    versions, issues = readiness._dependency_versions(online=True, transformer=True)

    assert versions["diffusers"] == "0.38.0"
    assert not [issue for issue in issues if issue.code == "dependency_version_mismatch"]


@pytest.mark.parametrize(
    ("local_world", "visible", "expected_codes"),
    [
        (8, 8, []),
        (8, 16, []),
        (16, 8, ["cuda_device_count"]),
        (16, 15, ["cuda_device_count"]),
        (16, 16, []),
        (32, 16, ["cuda_device_count"]),
    ],
)
def test_cuda_probe_requires_one_visible_device_per_local_rank(
    monkeypatch, local_world, visible, expected_codes
) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(local_world))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: visible)
    issues = []

    readiness._probe_cuda(issues, required=True)

    assert [issue.code for issue in issues] == expected_codes
