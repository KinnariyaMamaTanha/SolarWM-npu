"""Wan torchrun initialization and FSDP wrapping."""

from __future__ import annotations

import functools
import os
from collections.abc import Mapping
from contextlib import suppress
from datetime import timedelta
from typing import Any

from solar.errors import BackendContractError
from solar.runtime.accel import resolve_accelerator
from solar.runtime.topology import Topology


def apply_wan_activation_checkpointing(module: Any) -> int:
    """Wrap every Wan block with the configured non-reentrant policy."""

    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        apply_activation_checkpointing,
        checkpoint_wrapper,
    )

    from .modeling.causal_model import CausalWanAttentionBlock

    blocks = tuple(
        candidate
        for candidate in module.modules()
        if isinstance(candidate, CausalWanAttentionBlock)
    )
    if not blocks:
        raise BackendContractError("Wan activation checkpointing found no transformer blocks")
    block_ids = {id(candidate) for candidate in blocks}
    non_reentrant = functools.partial(
        checkpoint_wrapper,
        checkpoint_impl=CheckpointImpl.NO_REENTRANT,
    )
    apply_activation_checkpointing(
        module,
        checkpoint_wrapper_fn=non_reentrant,
        check_fn=lambda candidate: id(candidate) in block_ids,
    )
    return len(blocks)


def initialize_torchrun(sp_size: int, *, family: str = "wan22_ti2v_5b") -> Topology:
    """Bind a device and initialize the model's sequence-parallel group layout."""

    try:
        import torch.distributed as dist
    except ImportError as exc:
        raise BackendContractError("Wan distributed runtime requires torch") from exc
    from .sequence_parallel import init_sequence_parallel, reset_sequence_parallel_state

    accelerator = resolve_accelerator(
        requested=None if family == "wan22_ti2v_5b" else "cuda", require_accelerator=True
    )
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if local_world_size > accelerator.device_count or not (
        0 <= local_rank < accelerator.device_count
    ):
        raise BackendContractError(
            f"{accelerator.kind} visible device count={accelerator.device_count}, "
            f"LOCAL_WORLD_SIZE={local_world_size}, LOCAL_RANK={local_rank}; "
            "request one visible device per local process"
        )
    if "WORLD_SIZE" in os.environ:
        topology = Topology.from_environ(sp_size)
    else:
        topology = Topology(1, 0, 1, 0, int(sp_size))
    accelerator.bind(topology.local_rank)
    created_default_group = False
    if dist.is_initialized():
        if str(dist.get_backend()).lower() != accelerator.dist_backend:
            raise BackendContractError(
                f"existing process group backend={dist.get_backend()} is incompatible with "
                f"{accelerator.kind} backend={accelerator.dist_backend}"
            )
    elif topology.raw_world_size > 1:
        dist.init_process_group(
            backend=accelerator.dist_backend,
            init_method="env://",
            timeout=timedelta(hours=1),
        )
        created_default_group = True
    try:
        init_sequence_parallel(sp_size=int(sp_size), backend=accelerator.dist_backend)
    except Exception:
        reset_sequence_parallel_state()
        if created_default_group:
            with suppress(Exception):
                dist.destroy_process_group()
        raise
    return topology


def wrap_transformer_fsdp(module: Any, config: Mapping[str, Any], topology: Topology) -> Any:
    """Wrap every Wan transformer block with the configured mixed-precision policy."""

    family = str(config.get("model", {}).get("family", "wan22_ti2v_5b"))
    try:
        device = resolve_accelerator(
            requested=None if family == "wan22_ti2v_5b" else "cuda", require_accelerator=True
        ).device(topology.local_rank)
    except BackendContractError:
        # CPU modules support contract tests without allocating accelerator memory.
        parameter = next(module.parameters(), None)
        if parameter is None or parameter.device.type == "meta":
            raise
        device = parameter.device
    if topology.raw_world_size == 1:
        return module.to(device)
    import torch
    from torch.distributed.fsdp import (
        BackwardPrefetch,
        FullyShardedDataParallel,
        MixedPrecision,
        ShardingStrategy,
    )
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

    from .modeling.causal_model import CausalWanAttentionBlock
    from .sequence_parallel import get_fsdp_process_group

    train = config["train"]
    fsdp = train["fsdp"]
    strategy = {
        "HYBRID_SHARD": ShardingStrategy.HYBRID_SHARD,
        "FULL_SHARD": ShardingStrategy.FULL_SHARD,
        "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
        "NO_SHARD": ShardingStrategy.NO_SHARD,
    }[str(fsdp["strategy"])]
    policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={CausalWanAttentionBlock},
    )
    mixed = MixedPrecision(
        param_dtype=getattr(torch, str(fsdp["param_dtype"])),
        reduce_dtype=getattr(torch, str(fsdp["reduce_dtype"])),
        buffer_dtype=getattr(torch, str(fsdp.get("buffer_dtype", "bfloat16"))),
        cast_root_forward_inputs=bool(fsdp.get("cast_root_forward_inputs", True)),
    )
    wrapped = FullyShardedDataParallel(
        module,
        auto_wrap_policy=policy,
        process_group=get_fsdp_process_group(),
        sharding_strategy=strategy,
        mixed_precision=mixed,
        device_id=device,
        use_orig_params=True,
        forward_prefetch=True,
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        sync_module_states=False,
        limit_all_gathers=True,
    )
    if bool(fsdp.get("activation_checkpointing", False)):
        apply_wan_activation_checkpointing(wrapped)
    return wrapped


def cleanup_torchrun() -> None:
    import torch.distributed as dist

    from .sequence_parallel import reset_sequence_parallel_state

    try:
        try:
            accelerator = resolve_accelerator()
            if accelerator.kind != "cpu":
                device = accelerator.device(int(os.environ.get("LOCAL_RANK", "0")))
                accelerator.synchronize(device)
                accelerator.empty_cache(device)
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
    finally:
        reset_sequence_parallel_state()


__all__ = [
    "apply_wan_activation_checkpointing",
    "cleanup_torchrun",
    "initialize_torchrun",
    "wrap_transformer_fsdp",
]
