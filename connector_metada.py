import time
import logging
import msgspec
from typing import List, Tuple
from collections import defaultdict
import torch
import numpy as np
from nixl._api import nixl_agent as NixlWrapper
from utils import get_tensor_device_id

logger = logging.getLogger(__name__)

"""
Adapted from vllm/distributed/device_communicators/nixl.py of nvidia dynamo-vllm

currently we only support same TP size between prefill and decoding
and transfer of same GPU rank between prefill and decoding
the block_len of P and D must be the same
the tp_size of P and D must be the same
PP (pipeline parallelism) currently not supported
"""


class ConnectorArgs:
    engine_id: str = None
    tp_size: int = None

    # required by mooncake, not required by nixl
    hostname: str = None
    ib_device: str = None

    kv_type: str = None  # in ["Dense", "DeepSeek_MLA"]


class WorkerKVTransMeta(
        msgspec.Struct,
        omit_defaults=True,  # type: ignore[call-arg]
        # required for @cached_property.
        dict=True):
    """
    Note:
        must not assign actual value for these class members since the bug/spec of msgspec
        We found different workers may have different block_num, but layer_num, block_len, mem_type must be the same
    """

    # kv cache info
    layer_num: int = None
    block_num: int = None
    block_len: int = None

    # (key_addr, value_addr) of all layers
    kv_base_addrs: List[Tuple[int, int]] = None

    # device ids for CUDA tensors. Always 0 for CPU tensor
    kv_device_id: int = None

    # memory type of this worker's kv cache
    mem_type: str = None

    # nixl metadata of current worker
    agent_metadata: bytes = None

    # mooncake transfer engine session_id
    session_id: str = None


class KVTransMeta(
        msgspec.Struct,
        omit_defaults=True,  # type: ignore[call-arg]
        # required for @cached_property.
        dict=True):
    """
    One engine is responsible for managing multiple TP workers
    each worker owns a DynamoNixlConnector
    Note: must not assign actual value for these class members since the bug/spec of msgspec
    """

    engine_id: str = None
    tp_size: int = None

    # metadata of all workers, sorted by rank, len(workers_metadata) must equals to tp_size
    workers_metadata: List[WorkerKVTransMeta] = None

    def check(self):
        if tp_size != len(workers_metadata):
            raise ValueError(f"tp_size {tp_size} != workers_metadata num {len(workers_metadata)}")
