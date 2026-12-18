from __future__ import annotations

import hashlib
import json
import random
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from solar.backends.wan22 import create_backend
from solar.backends.wan22.runtime import stage2
from solar.backends.wan22.runtime.checkpoint import checkpoint_contract
from solar.checkpoint import assert_resume_compatible
from solar.cli import main
from solar.config import load_config
from solar.config.loader import canonical_json
from solar.errors import BackendContractError
from solar.runtime import accel, attention

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs" / "solar_wm" / "wan22_ti2v_5b"
TRAINING_CONFIGS = (
    "train_stage0p5_fm_81f.yaml",
    "train_stage1_tf_fm_81f.yaml",
    "train_stage1_tf_anyflow_v1_5_81f.yaml",
    "train_stage2_sgf_81f.yaml",
)
OFFLOAD_VALUES = (None, False, True)


def _offload_overrides(value: bool | None) -> list[str]:
    return [] if value is None else [f"runtime.offload_frozen_components={str(value).lower()}"]


def _mock_accelerator(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    monkeypatch.setenv("SOLAR_ACCELERATOR", kind)
    probe = accel.AcceleratorProbe(
        requested=kind,
        kind=kind,
        available=True,
        device_count=8,
        dist_backend="hccl" if kind == "npu" else "nccl",
        torch_available=True,
        cuda_available=kind == "cuda",
        npu_available=kind == "npu",
    )
    monkeypatch.setattr(accel, "probe_accelerator", lambda requested=None: probe)


@pytest.mark.parametrize("filename", TRAINING_CONFIGS)
@pytest.mark.parametrize("offload", OFFLOAD_VALUES, ids=("omitted", "false", "true"))
def test_offload_is_optional_and_accepts_strict_booleans(filename, offload):
    resolved = load_config(CONFIGS / filename, _offload_overrides(offload))
    before = canonical_json(resolved.values)
    create_backend(family="wan22_ti2v_5b").validate_config(resolved.values)
    assert canonical_json(resolved.values) == before
    runtime = resolved.values["runtime"]
    if offload is None:
        assert "offload_frozen_components" not in runtime
    else:
        assert runtime["offload_frozen_components"] is offload


@pytest.mark.parametrize("filename", TRAINING_CONFIGS)
@pytest.mark.parametrize("value", (None, 0, 1, 0.0, 1.0, "false", "true", "", [], {}))
def test_offload_rejects_non_booleans(filename, value):
    config = load_config(CONFIGS / filename).mutable_copy()
    config["runtime"]["offload_frozen_components"] = value
    with pytest.raises(BackendContractError, match=r"runtime\.offload_frozen_components"):
        create_backend(family="wan22_ti2v_5b").validate_config(config)


@pytest.mark.parametrize("filename", TRAINING_CONFIGS[1:])
@pytest.mark.parametrize("offload", OFFLOAD_VALUES, ids=("omitted", "false", "true"))
@pytest.mark.parametrize("compile_flex", (None, False), ids=("missing", "false"))
def test_offload_does_not_relax_stage1_or_stage2_compile_contract(filename, offload, compile_flex):
    config = load_config(CONFIGS / filename, _offload_overrides(offload)).mutable_copy()
    if compile_flex is None:
        config["runtime"].pop("compile_flex", None)
    else:
        config["runtime"]["compile_flex"] = compile_flex
    with pytest.raises(BackendContractError, match=r"runtime\.compile_flex"):
        create_backend(family="wan22_ti2v_5b").validate_config(config)


@pytest.mark.parametrize("filename", TRAINING_CONFIGS)
def test_offload_config_and_cli_identity_are_accelerator_independent(filename, monkeypatch, capsys):
    path = CONFIGS / filename
    source_digest = hashlib.blake2s(path.read_bytes()).hexdigest()
    resolved_digests = set()
    for offload in OFFLOAD_VALUES:
        overrides = _offload_overrides(offload)
        original = load_config(path, overrides)
        original_bytes = canonical_json(original.values)
        expected_digest = hashlib.blake2s(original_bytes).hexdigest()
        resolved_digests.add(expected_digest)
        expected_output = None
        for kind, compile_env in product(("cuda", "npu"), (None, "0", "1")):
            _mock_accelerator(monkeypatch, kind)
            if compile_env is None:
                monkeypatch.delenv("SOLARWM_COMPILE_FLEX", raising=False)
            else:
                monkeypatch.setenv("SOLARWM_COMPILE_FLEX", compile_env)
            policy = accel.resolve_wan5b_execution_policy(original.values)
            assert policy["offload_frozen_components"] is (offload is True)
            assert canonical_json(original.values) == original_bytes
            resolved = load_config(path, overrides)
            assert resolved.source_digest == source_digest
            assert resolved.resolved_digest == expected_digest
            assert canonical_json(resolved.values) == original_bytes
            args = ["config", "resolve", "--config", str(path)]
            for override in overrides:
                args.extend(("--set", override))
            assert main(args) == 0
            output = capsys.readouterr().out
            payload = json.loads(output)
            assert payload["source_digest"] == source_digest
            assert payload["resolved_digest"] == expected_digest
            assert payload["config"] == original.values
            if expected_output is None:
                expected_output = output
            assert output == expected_output
    # Offload is explicit source configuration, never an accelerator-derived default.
    assert len(resolved_digests) == len(OFFLOAD_VALUES)


@pytest.mark.parametrize("filename", TRAINING_CONFIGS)
def test_offload_preserves_checkpoint_contract_and_exact_resume(filename):
    receipts = {
        role: stage2.RoleCheckpointReceipt(
            role=role,
            path=ROOT / f"{role}.pt",
            object_bytes=1,
            step=3000 if role == "student" else 30000,
            weights="ema" if role == "student" else "live",
            stage="stage1" if role == "student" else "stage0p5",
            objective="anyflow_forward_map:v1_5" if role == "student" else "flow_matching",
            camera_translation_transform="linear",
        )
        for role in ("student", "teacher", "critic")
    }
    contracts = []
    for offload in OFFLOAD_VALUES:
        config = load_config(CONFIGS / filename, _offload_overrides(offload)).values
        contract = (
            stage2.stage2_checkpoint_contract(config, receipts)
            if config["train"]["stage"] == "stage2"
            else checkpoint_contract(config)
        )
        contracts.append(contract)
    for expected, actual in product(contracts, repeat=2):
        assert expected.as_dict() == actual.as_dict()
        assert_resume_compatible(expected, actual)


class _PolicyGatePassed(Exception):
    pass


@pytest.mark.parametrize("kind", ("cuda", "npu"))
@pytest.mark.parametrize("compile_env", (None, "0", "1"), ids=("unset", "0", "1"))
@pytest.mark.parametrize("fusion_available", (False, True), ids=("no-fusion", "fusion"))
def test_stage2_build_compile_environment_policy_gate(
    kind, compile_env, fusion_available, monkeypatch
):
    pytest.importorskip("torch")
    config = load_config(CONFIGS / TRAINING_CONFIGS[-1]).values
    _mock_accelerator(monkeypatch, kind)
    if compile_env is None:
        monkeypatch.delenv("SOLARWM_COMPILE_FLEX", raising=False)
    else:
        monkeypatch.setenv("SOLARWM_COMPILE_FLEX", compile_env)
    topology = SimpleNamespace(raw_world_size=config["distributed"]["world_size"], local_rank=0)
    monkeypatch.setattr(stage2, "initialize_torchrun", lambda *args, **kwargs: topology)
    fusion_probe = Mock(return_value=fusion_available)
    monkeypatch.setattr(attention, "npu_fusion_attention_available", fusion_probe)
    # Cover a module-level import as well as a lazy import at the policy gate.
    if hasattr(stage2, "npu_fusion_attention_available"):
        monkeypatch.setattr(stage2, "npu_fusion_attention_available", fusion_probe)
    verify = Mock(side_effect=_PolicyGatePassed)
    monkeypatch.setattr(stage2, "verify_role_checkpoint", verify)
    ready = Mock(side_effect=AssertionError("readiness ran before checkpoint verification"))
    allocate = Mock(side_effect=AssertionError("model allocation ran before policy gate"))
    monkeypatch.setattr(stage2, "probe_runtime", ready)
    monkeypatch.setattr(stage2, "build_diffusion_architecture", allocate)
    accepted = (compile_env == "1") if kind == "cuda" else fusion_available
    if accepted:
        with pytest.raises(_PolicyGatePassed):
            stage2.build_stage2_runtime(config)
        verify.assert_called_once()
        assert verify.call_args.args[0].role == "student"
    else:
        match = (
            r"SOLARWM_COMPILE_FLEX"
            if kind == "cuda"
            else r"(?i)(npu.*fusion|fusion.*attention|segmented)"
        )
        with pytest.raises(BackendContractError, match=match):
            stage2.build_stage2_runtime(config)
        verify.assert_not_called()
    ready.assert_not_called()
    allocate.assert_not_called()


def _tiny_component(kind):
    import torch

    from solar.backends.wan22.runtime.components import Wan5BVAE, WanDiffusion, WanTextEncoder

    class Module(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.25), requires_grad=False)
            self.placement = "cpu"
            self.moves = []
            self.during = []

        def to(self, device):
            self.placement = str(device)
            self.moves.append(str(device))
            return self

        def forward(self, value, *args, **kwargs):
            self.during.append(self.placement)
            assert self.placement == "cpu:0"
            return value.float() * self.weight + torch.rand_like(value.float())

        def encode(self, value, scale):
            return self(value)

    cls = {"text": WanTextEncoder, "vae": Wan5BVAE, "teacher": WanDiffusion}[kind]
    component = cls.__new__(cls)
    component.module = Module()
    if kind == "text":
        component.tokenizer = lambda prompts, **kwargs: (torch.ones(1, 2), torch.ones(1, 2))
    elif kind == "vae":
        component._mean, component._std = torch.zeros(1), torch.ones(1)
    else:
        component.frame_sequence_length = component.num_output_frames = 1
        component.camera_translation_transform = "linear"
    return component


def _component_forward(component, kind):
    import torch

    if kind == "text":
        return component(["prompt"])["prompt_embeds"]
    value = torch.ones(1, 2, 1, 1, 1, dtype=torch.bfloat16)
    if kind == "vae":
        return component.encode(value)
    return component(value, {"prompt_embeds": torch.ones(1, 2)}, {}, torch.ones(1))


@pytest.mark.parametrize("kind", ("text", "vae", "teacher"))
def test_frozen_offload_preserves_placement_outputs_dtype_and_rng(kind, monkeypatch):
    torch = pytest.importorskip("torch")
    resident, offloaded = _tiny_component(kind), _tiny_component(kind)
    resident.module.placement = "cpu:0"
    offloaded.configure_offload("cpu:0", enabled=True)
    assert offloaded.module.placement == "cpu"
    offloaded.module.moves.clear()
    empty_cache = Mock()
    monkeypatch.setattr(accel, "empty_cache", empty_cache)
    initial = torch.get_rng_state()
    expected = _component_forward(resident, kind)
    expected_rng = torch.get_rng_state()
    torch.set_rng_state(initial)
    actual = _component_forward(offloaded, kind)
    assert torch.equal(actual, expected)
    assert actual.dtype == expected.dtype
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert offloaded.module.during == ["cpu:0"]
    assert offloaded.module.placement == "cpu"
    assert offloaded.module.moves == ["cpu:0", "cpu"]
    empty_cache.assert_called_once_with("cpu:0")


def test_teacher_reentrant_residency_groups_two_forwards(monkeypatch):
    pytest.importorskip("torch")
    teacher = _tiny_component("teacher")
    teacher.configure_offload("cpu:0", enabled=True)
    teacher.module.moves.clear()
    empty_cache = Mock()
    monkeypatch.setattr(accel, "empty_cache", empty_cache)
    with teacher.resident_on_device(), teacher.resident_on_device():
        _component_forward(teacher, "teacher")
        _component_forward(teacher, "teacher")
        assert teacher.module.moves == ["cpu:0"]
        empty_cache.assert_not_called()
    assert teacher.module.during == ["cpu:0", "cpu:0"]
    assert teacher.module.moves == ["cpu:0", "cpu"]
    assert teacher.module.placement == "cpu"
    empty_cache.assert_called_once_with("cpu:0")


def test_stage2_outer_steps_and_full_resume_toggle_frozen_offload(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import numpy as np

    from solar.backends.wan22.runtime.components import WanDiffusion

    class Score(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.25))

        def forward(self, value, **kwargs):
            return value * self.weight + kwargs["context"].mean() * 0.01

    class Reader:
        position = 0

        def __iter__(self):
            return self

        def __next__(self):
            position = self.position
            self.position += 1
            return {
                "sample_ids": [str(position)],
                "pixels": torch.ones(1, 1, 1, 1, 1),
                "prompts": [str(position)],
                "camera": {},
            }

        def state_dict(self):
            return {"position": self.position}

        def load_state_dict(self, state):
            self.position = state["position"]

    def build(offload):
        config = load_config(CONFIGS / TRAINING_CONFIGS[-1]).mutable_copy()
        config["runtime"].update(
            output_dir=str(tmp_path / "run"), offload_frozen_components=offload
        )
        config["distributed"].update(world_size=1, sequence_parallel_size=1)
        config["train"]["critic_updates_per_student"] = 1
        config["train"]["ema"]["start_step"] = 1
        config["model"]["frame_sequence_length"] = 1
        roles = {
            name: WanDiffusion(
                Score(), timestep_shift=1, frame_sequence_length=1, num_output_frames=2
            )
            for name in ("student", "teacher", "critic")
        }
        roles["teacher"].module.requires_grad_(False)
        roles["teacher"].configure_offload("cpu:0", enabled=offload)
        optimizers = [
            torch.optim.AdamW(roles[name].module.parameters(), lr=0.01)
            for name in ("student", "critic")
        ]
        codec = SimpleNamespace(
            vae=None,
            encode_stage2_batch=lambda **kwargs: {
                "latents": torch.ones(1, 2, 1, 1, 1),
                "prompt_embeds": torch.tensor([[float(kwargs["sample_ids"][0]) + 1]]),
                "camera": {},
            },
        )
        receipts = {
            name: stage2.RoleCheckpointReceipt(
                name, tmp_path / f"{name}.pt", 1, 100, "live", "stage0p5", "flow_matching", "linear"
            )
            for name in roles
        }
        runtime = stage2.Wan5BStage2Runtime(
            config,
            **roles,
            codec=codec,
            text_encoder=lambda _: {"prompt_embeds": torch.zeros(1, 1)},
            batches=Reader(),
            student_optimizer=optimizers[0],
            critic_optimizer=optimizers[1],
            student_scheduler=torch.optim.lr_scheduler.LambdaLR(optimizers[0], lambda _: 1),
            critic_scheduler=torch.optim.lr_scheduler.LambdaLR(optimizers[1], lambda _: 1),
            topology=SimpleNamespace(raw_rank=0, sp_rank=0),
            role_receipts=receipts,
            device="cpu",
        )

        # Keep real SGF losses/score forwards; replace the expensive video rollout only.
        def rollout(clean, condition, camera, *, require_grad):
            output = runtime.student.module.weight.expand_as(clean) + torch.rand_like(clean) * 0.1
            if not require_grad:
                output = output.detach()
            return SimpleNamespace(
                output=output, loss_mask=torch.ones_like(clean, dtype=torch.bool)
            )

        runtime._run_student_rollout = rollout
        runtime._sample_score_timestep = lambda batch, frames: torch.full((batch, frames), 500.0)
        return runtime

    monkeypatch.setattr(accel, "empty_cache", Mock())
    runtime = build(False)
    initial_student = runtime.student.module.weight.detach().clone()
    initial_critic = runtime.critic.module.weight.detach().clone()
    assert runtime.train_outer_step()["student_updated"] == 0
    assert torch.equal(runtime.student.module.weight, initial_student)
    assert not torch.equal(runtime.critic.module.weight, initial_critic)
    assert runtime.train_outer_step()["student_updated"] == 1
    assert not torch.equal(runtime.student.module.weight, initial_student)
    assert (runtime.global_step, runtime.student_step, runtime.data.position) == (2, 1, 3)
    runtime.save_checkpoint(2)
    checkpoint = tmp_path / "run/checkpoint_model_000002"
    assert all((checkpoint / name).is_file() for name in ("critic.pt", "model.pt"))
    expected_rng = (random.random(), np.random.random(), torch.rand(4))
    expected_batch = runtime.data.position
    expected_metrics = runtime.train_outer_step()
    expected_weights = [
        role.module.weight.detach().clone() for role in (runtime.student, runtime.critic)
    ]
    resumed = build(True)
    restored = stage2.load_stage2_checkpoint(resumed, checkpoint)
    assert (restored.step, restored.student_step) == (2, 1)
    assert resumed.config["runtime"]["offload_frozen_components"] is True
    assert resumed.data.position == expected_batch
    assert random.random() == expected_rng[0]
    assert np.random.random() == expected_rng[1]
    assert torch.equal(torch.rand(4), expected_rng[2])
    assert resumed.train_outer_step() == expected_metrics
    assert (resumed.global_step, resumed.student_step, resumed.data.position) == (3, 2, 5)
    assert resumed.student_scheduler.state_dict() == runtime.student_scheduler.state_dict()
    assert resumed.critic_scheduler.state_dict() == runtime.critic_scheduler.state_dict()
    assert resumed.ema.num_updates == runtime.ema.num_updates == 2
    assert torch.equal(resumed.ema.shadow["weight"], runtime.ema.shadow["weight"])
    for role, expected in zip((resumed.student, resumed.critic), expected_weights, strict=True):
        assert torch.equal(role.module.weight, expected)
