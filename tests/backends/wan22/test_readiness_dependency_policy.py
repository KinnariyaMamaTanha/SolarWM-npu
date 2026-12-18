from __future__ import annotations

from types import SimpleNamespace

import pytest

from solar.backends.wan22 import contracts
from solar.backends.wan22.runtime import distributed, readiness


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


@pytest.mark.parametrize("kind", ["cuda", "npu"])
@pytest.mark.parametrize(
    ("local_world", "visible", "expected_codes"),
    [
        (8, 8, []),
        (8, 16, []),
        (16, 8, ["{kind}_device_count"]),
        (16, 15, ["{kind}_device_count"]),
        (16, 16, []),
        (32, 16, ["{kind}_device_count"]),
    ],
)
def test_accelerator_probe_requires_one_visible_device_per_local_rank(
    monkeypatch, kind, local_world, visible, expected_codes
) -> None:
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(local_world))
    monkeypatch.setattr(
        "solar.runtime.accel.probe_accelerator",
        lambda: SimpleNamespace(
            available=True,
            kind=kind,
            requested=kind,
            device_count=visible,
            error_code=None,
            error_message=None,
        ),
    )
    issues = []

    readiness._probe_accelerator(issues, required=True, family="wan22_ti2v_5b")

    assert [issue.code for issue in issues] == [code.format(kind=kind) for code in expected_codes]


def test_preencode_dependency_probe_skips_transformer_dependencies(monkeypatch) -> None:
    monkeypatch.setattr(readiness.importlib.util, "find_spec", lambda _name: None)

    versions, issues = readiness._dependency_versions(online=True, transformer=False)

    assert "diffusers" not in versions
    assert "flash_attention" not in versions
    assert "npu_fusion_attention" not in versions
    assert not [
        issue
        for issue in issues
        if issue.code in {"flash_attention_missing", "npu_attention_missing"}
    ]


def test_npu_transformer_uses_fusion_attention(monkeypatch) -> None:
    monkeypatch.setattr(readiness.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr("solar.runtime.attention.npu_fusion_attention_available", lambda: True)

    versions, issues = readiness._dependency_versions(
        online=False, transformer=True, accelerator_kind="npu"
    )

    assert versions["npu_fusion_attention"] == "available"
    assert "flash_attention" not in versions
    assert not [issue for issue in issues if issue.code == "npu_attention_missing"]


def test_npu_transformer_reports_missing_fusion_attention(monkeypatch) -> None:
    monkeypatch.setattr(readiness.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr("solar.runtime.attention.npu_fusion_attention_available", lambda: False)

    _versions, issues = readiness._dependency_versions(
        online=False, transformer=True, accelerator_kind="npu"
    )

    assert [issue.code for issue in issues if issue.code == "npu_attention_missing"] == [
        "npu_attention_missing"
    ]


def test_cuda_transformer_still_requires_flash_attention(monkeypatch) -> None:
    monkeypatch.setattr(readiness.importlib.util, "find_spec", lambda _name: None)

    _versions, issues = readiness._dependency_versions(
        online=False, transformer=True, accelerator_kind="cuda"
    )

    assert [issue.code for issue in issues if issue.code == "flash_attention_missing"] == [
        "flash_attention_missing"
    ]


@pytest.mark.parametrize("device", ["cuda", "auto"])
def test_ti2v_ema_accepts_cuda_or_auto(device) -> None:
    train = {
        "ema": {
            "enabled": True,
            "device": device,
            "dtype": "float32",
            "sharded": True,
            "decay": 0.9999,
            "start_step": 0,
        }
    }
    route = SimpleNamespace(
        family=contracts.WAN_TI2V_5B,
        stage="stage0p5",
        objective="flow_matching",
    )

    contracts._validate_ema(train, route)


@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_ti2v_ema_rejects_cpu_and_npu(device) -> None:
    train = {
        "ema": {
            "enabled": True,
            "device": device,
            "dtype": "float32",
            "sharded": True,
        }
    }
    route = SimpleNamespace(
        family=contracts.WAN_TI2V_5B,
        stage="stage0p5",
        objective="flow_matching",
    )

    with pytest.raises(
        contracts.BackendContractError, match=r"train\.ema\.device must be cuda or auto"
    ):
        contracts._validate_ema(train, route)


def test_a14b_ema_still_requires_cuda() -> None:
    train = {
        "ema": {
            "enabled": True,
            "device": "auto",
            "dtype": "float32",
            "sharded": True,
        }
    }
    route = SimpleNamespace(
        family=contracts.WAN_I2V_A14B,
        stage="stage0p5",
        objective="flow_matching",
    )

    with pytest.raises(contracts.BackendContractError, match=r"train\.ema\.device must be cuda"):
        contracts._validate_ema(train, route)


def test_initialize_torchrun_world_size_one_does_not_initialize_process_group(monkeypatch) -> None:
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    accelerator = SimpleNamespace(
        kind="cuda",
        device_count=1,
        dist_backend="nccl",
        bind=lambda _rank: None,
    )
    monkeypatch.setattr(distributed, "resolve_accelerator", lambda **_kwargs: accelerator)
    monkeypatch.setattr(
        distributed, "init_sequence_parallel", lambda **_kwargs: None, raising=False
    )
    monkeypatch.setattr(distributed, "reset_sequence_parallel_state", lambda: None, raising=False)
    import torch.distributed as dist

    monkeypatch.setattr(dist, "is_initialized", lambda: False)

    def init_process_group(**_kwargs):
        pytest.fail("single-rank process group should not initialize")

    monkeypatch.setattr(dist, "init_process_group", init_process_group)

    topology = distributed.initialize_torchrun(1)

    assert topology.raw_world_size == 1
