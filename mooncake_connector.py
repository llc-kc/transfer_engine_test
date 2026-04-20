import json
import time
import uuid
import logging
import torch
from typing import Dict, List, Optional, Tuple, Union
from mooncake_te import MooncakeTransferEngine
from connector_metada import ConnectorArgs, WorkerKVTransMeta, KVTransMeta
from utils import get_local_ip_by_remote, get_tensor_device_id, group_concurrent_contiguous

logger = logging.getLogger(__name__)


class MooncakeConnector:
    def __init__(self, connector_args: ConnectorArgs, tp_rank: int):
        """
        rank of tp
        currently only support transfer between P and D of the same rank
        the cuda device id does not necessarily equal so tp_rank
        """
        logger.info("Initializing NIXL wrapper")
        self.connector_args = connector_args
        self.engine_id = connector_args.engine_id
        self.tp_size = connector_args.tp_size
        self.tp_rank = tp_rank
        self.kv_type = connector_args.kv_type

        self.engine = MooncakeTransferEngine(hostname=connector_args.hostname,
                                             gpu_id=tp_rank,
                                             ib_device=connector_args.ib_device)

        self.metadata = WorkerKVTransMeta()
        self.remote_metadatas = {}

    def register_kv_caches(self, kv_caches: List[torch.Tensor]):
        """
        To do:
            maybe we need register a output_id tensor. And potentially output hidden tensor for speculative decoding
        """
        if self.kv_type == "Dense":
            self.register_kv_caches_dense(kv_caches)
        elif self.kv_type == "DeepSeek_MLA":
            self.register_kv_caches_mla(kv_caches)
        else:
            raise ValueError(f"unsupported kv_type {self.kv_type}")

        self.metadata.session_id = self.engine.get_session_id()

    def register_kv_caches_dense(self, kv_caches: List[torch.Tensor]):
        """
        register kv_cache of this worker
            kv_caches: kv_caches of this tp_worker.
            kv_caches is List[torch.Tensor], the shape is [2, block_num, block_size, num_heads, head_dim]
            num_heads is max(num_key_value_heads // tp_size, 1) for each TP worker
        Note the VLLM pack key and value cache of each layer in one tensor, while sglang use two tensors
        """
        shape = kv_caches[0].shape
        dtype = kv_caches[0].dtype
        device = kv_caches[0].device
        print(f"begin register_kv_caches_dense, num:{len(kv_caches)}, {shape=}, {dtype=}, {device=}")
        assert len(shape) == 5

        _, block_num, block_size, num_heads, head_dim = shape
        self.metadata.block_len = block_size * num_heads * head_dim * kv_caches[0].element_size()
        self.metadata.layer_num = len(kv_caches)
        self.metadata.block_num = block_num

        print(f"block_len:{self.metadata.block_len}")
        print(f"layer_num:{self.metadata.layer_num}")
        print(f"block_num:{self.metadata.block_num}")

        is_cuda_tensor = str(device).lower().find("cuda") >= 0
        self.metadata.mem_type = "VRAM" if is_cuda_tensor else "DRAM"
        self.metadata.kv_device_id = get_tensor_device_id(kv_caches[0])

        # we register key anv value independently
        k_v_cache_size = kv_caches[0].numel() * kv_caches[0].element_size() // 2
        kv_base_addrs = []
        # Note key, value use one packed tensor in VLLM
        for key_cache, value_cache in kv_caches:
            key_addr = key_cache.data_ptr()
            val_addr = value_cache.data_ptr()
            kv_base_addrs.append((key_addr, val_addr))
            self.engine.register(key_addr, k_v_cache_size)
            self.engine.register(val_addr, k_v_cache_size)
        self.metadata.kv_base_addrs = kv_base_addrs

    def register_kv_caches_mla(self, kv_caches: List[torch.Tensor]):
        """
        register kv_cache of this worker
            kv_caches: kv_caches of this tp_worker.
            kv_caches is List[torch.Tensor], the shape is [block_num, block_size, hidden]
        """
        shape = kv_caches[0].shape
        dtype = kv_caches[0].dtype
        device = kv_caches[0].device
        print(f"begin register_kv_caches_mla, num:{len(kv_caches)}, {shape=}, {dtype=}, {device=}")
        assert len(shape) == 3

        block_num, block_size, kv_hidden = shape
        self.metadata.block_len = block_size * kv_hidden * kv_caches[0].element_size()
        self.metadata.layer_num = len(kv_caches)
        self.metadata.block_num = block_num
        print(f"block_len:{self.metadata.block_len}")
        print(f"layer_num:{self.metadata.layer_num}")
        print(f"block_num:{self.metadata.block_num}")

        is_cuda_tensor = str(device).lower().find("cuda") >= 0
        self.metadata.mem_type = "VRAM" if is_cuda_tensor else "DRAM"
        self.metadata.kv_device_id = get_tensor_device_id(kv_caches[0])

        # we register key anv value independently
        cache_size = kv_caches[0].numel() * kv_caches[0].element_size()
        kv_base_addrs = []
        # Note key, value use one packed tensor in VLLM
        for _tensor in kv_caches:
            base_addr = _tensor.data_ptr()
            kv_base_addrs.append((base_addr, 0))
            self.engine.register(base_addr, cache_size)
        self.metadata.kv_base_addrs = kv_base_addrs

    def __del__(self):
        self.shutdown()

    def shutdown(self):
        print("begin shutdown")
        for _addrs in self.metadata.kv_base_addrs:
            for _addr in _addrs:
                if _addr:
                    self.engine.deregister(_addr)

    @property
    def layer_num(self):
        return self.metadata.layer_num

    @property
    def block_num(self):
        return self.metadata.block_num

    @property
    def block_len(self):
        return self.metadata.block_len

    @property
    def kv_device_id(self):
        return self.metadata.kv_device_id

    def _check_remote_metadata(self, kv_metadata: KVTransMeta):
        if kv_metadata.tp_size != self.tp_size:
            raise ValueError(f"kv_metadata.tp_size {kv_metadata.tp_size} != local tp_size {self.tp_size}")
        remote_layer_num = kv_metadata.workers_metadata[0].layer_num
        remote_block_len = kv_metadata.workers_metadata[0].block_len

        if remote_layer_num != self.layer_num:
            raise ValueError(f"remote_layer_num {remote_layer_num} != local layer_num {self.layer_num}")
        if remote_block_len != self.block_len:
            raise ValueError(f"remote_block_len {remote_block_len} != local block_len {self.block_len}")

    def add_remote_metadata(self, kv_metadata: KVTransMeta):
        self._check_remote_metadata(kv_metadata)

        engine_id = kv_metadata.engine_id
        self.remote_metadatas[engine_id] = kv_metadata

    def transfer_kvcache(self, method, remote_engine_id, remote_block_ids, local_block_ids):
        """
        method: "READ" or "WRITE"
        transfer is based on index created by _prep_xfer_dlist
        to do: we also need a method to transfer aux data
        """
        if self.kv_type == "Dense":
            return self.transfer_kvcache_dense(method, remote_engine_id, remote_block_ids, local_block_ids)
        elif self.kv_type == "DeepSeek_MLA":
            return self.transfer_kvcache_mla(method, remote_engine_id, remote_block_ids, local_block_ids)
        else:
            raise ValueError(f"unsupported kv_type {self.kv_type}")
        return -1

    def transfer_kvcache_dense(self, method, remote_engine_id, remote_block_ids, local_block_ids):
        """
        method: "READ" or "WRITE"
        """
        print("begin transfer_kvcache_dense")
        assert method in ["READ", "WRITE"]
        if len(remote_block_ids) != len(local_block_ids):
            raise ValueError(f"remote_block_ids num {len(remote_block_ids)} != local_block_ids num {len(local_block_ids)}")

        remote_meta = self.remote_metadatas.get(remote_engine_id)
        assert remote_meta is not None

        remote_session_id = remote_meta.workers_metadata[self.tp_rank].session_id
        remote_kv_base_addrs = remote_meta.workers_metadata[self.tp_rank].kv_base_addrs
        local_kv_base_addrs = self.metadata.kv_base_addrs
        transfer_func = self.engine.transfer_sync_write if method == "WRITE" else self.engine.transfer_sync_read

        # group by indices
        local_blocks_group, remote_blocks_group = group_concurrent_contiguous(local_block_ids, remote_block_ids)
        block_bytes = self.block_len
        for layer_id in range(self.layer_num):
            local_key_addr, local_value_addr = local_kv_base_addrs[layer_id]
            remote_key_addr, remote_value_addr = remote_kv_base_addrs[layer_id]
            local_remote_base_addr_pairs = [(local_key_addr, remote_key_addr), (local_value_addr, remote_value_addr)]

            for local_base_addr, remote_base_addr in local_remote_base_addr_pairs:
                for local_indices, remote_indices in zip(local_blocks_group, remote_blocks_group):
                    assert len(local_indices) == len(remote_indices)
                    src_addr = local_base_addr + int(local_indices[0]) * block_bytes
                    dst_addr = remote_base_addr + int(remote_indices[0]) * block_bytes
                    length = len(local_indices) * block_bytes

                    # TODO: make async later
                    status = transfer_func(remote_session_id, src_addr, dst_addr, length)
                    if status != 0:
                        logger.error(f"transfer_sync failed, {remote_session_id=}, {src_addr=}, {dst_addr=}, {length=}")
                        return status
        return 0

    def transfer_kvcache_mla(self, method, remote_engine_id, remote_block_ids, local_block_ids):
        """
        method: "READ" or "WRITE"
        """
        print("begin transfer_kvcache_mla")
        assert method in ["READ", "WRITE"]
        if len(remote_block_ids) != len(local_block_ids):
            raise ValueError(f"remote_block_ids num {len(remote_block_ids)} != local_block_ids num {len(local_block_ids)}")

        remote_meta = self.remote_metadatas.get(remote_engine_id)
        assert remote_meta is not None

        remote_session_id = remote_meta.workers_metadata[self.tp_rank].session_id
        remote_kv_base_addrs = remote_meta.workers_metadata[self.tp_rank].kv_base_addrs
        local_kv_base_addrs = self.metadata.kv_base_addrs
        transfer_func = self.engine.transfer_sync_write if method == "WRITE" else self.engine.transfer_sync_read

        # group by indices
        local_blocks_group, remote_blocks_group = group_concurrent_contiguous(local_block_ids, remote_block_ids)
        block_bytes = self.block_len
        for layer_id in range(self.layer_num):
            local_base_addr = local_kv_base_addrs[layer_id][0]
            remote_base_addr = remote_kv_base_addrs[layer_id][0]

            for local_indices, remote_indices in zip(local_blocks_group, remote_blocks_group):
                assert len(local_indices) == len(remote_indices)
                src_addr = local_base_addr + int(local_indices[0]) * block_bytes
                dst_addr = remote_base_addr + int(remote_indices[0]) * block_bytes
                length = len(local_indices) * block_bytes

                # TODO: make async later
                status = transfer_func(remote_session_id, src_addr, dst_addr, length)
                if status != 0:
                    logger.error(f"transfer_sync failed, {remote_session_id=}, {src_addr=}, {dst_addr=}, {length=}")
                    return status
        return 0

    def read_blocks(self, remote_engine_id, remote_block_ids, local_block_ids):
        """
        to do:
        sort remote_block_ids/local_block_ids
        merge block ids of several request
        avoid transfer remote_block_ids that have been cached in remote
        """
        return self.transfer_kvcache("READ", remote_engine_id, remote_block_ids, local_block_ids)

    def write_blocks(self, remote_engine_id, remote_block_ids, local_block_ids):
        """
        to do:
        sort remote_block_ids/local_block_ids
        merge block ids of several request
        avoid transfer remote_block_ids that have been cached in remote
        """
        return self.transfer_kvcache("WRITE", remote_engine_id, remote_block_ids, local_block_ids)


if __name__ == "__main__":
    import msgspec

    # kv_type = "Dense"
    # layer_num = 1
    # num_gpu_blocks = 10240
    # block_size = 16
    # num_kv_heads = 4
    # head_size = 128
    # kv_shape = [2, num_gpu_blocks, block_size, num_kv_heads, head_size]

    kv_type = "DeepSeek_MLA"
    layer_num = 61
    num_gpu_blocks = 1024
    block_size = 64
    kv_hidden = 576
    kv_shape = [num_gpu_blocks, block_size, kv_hidden]

    kv_tensors_src = [torch.zeros(*kv_shape).to(torch.float16).to("cuda:0") for i in range(layer_num)]
    kv_tensors_dst = [torch.zeros(*kv_shape).to(torch.float16).to("cuda:1") for i in range(layer_num)]
    print("tensor_dst sum:", kv_tensors_dst[0].sum())

    connector_args_src = ConnectorArgs()
    connector_args_dst = ConnectorArgs()

    hostname = get_local_ip_by_remote()
    ib_device = "mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7"
    # ib_device = "mlx5_0"
    print("hostname:", hostname)
    print("ib_device:", ib_device)

    connector_args_src.engine_id = str(uuid.uuid4())
    connector_args_src.hostname = hostname
    connector_args_src.ib_device = ib_device
    connector_args_src.tp_size = 1
    connector_args_src.kv_type = kv_type

    connector_args_dst.engine_id = str(uuid.uuid4())
    connector_args_dst.hostname = hostname
    connector_args_dst.ib_device = ib_device
    connector_args_dst.tp_size = 1
    connector_args_dst.kv_type = kv_type

    connector_src = MooncakeConnector(connector_args_src, tp_rank=0)
    connector_dst = MooncakeConnector(connector_args_dst, tp_rank=0)

    print("begin register_kv_caches")
    connector_src.register_kv_caches(kv_tensors_src)
    connector_dst.register_kv_caches(kv_tensors_dst)

    metadata_dst = KVTransMeta()
    metadata_dst.engine_id = connector_dst.engine_id
    metadata_dst.tp_size = 1
    metadata_dst.workers_metadata = [connector_dst.metadata]
    print("metadata_dst:", metadata_dst)

    metadata_dst_enc = msgspec.msgpack.encode(metadata_dst)
    metadata_dst_dec = msgspec.msgpack.decode(metadata_dst_enc, type=KVTransMeta)
    connector_src.add_remote_metadata(metadata_dst_dec)

    local_kv_indices = list(range(num_gpu_blocks))
    remote_kv_indices = list(range(num_gpu_blocks))
    remote_engine_id = connector_dst.engine_id

    # test write
    for i in range(4):
        [_tensor.add_(1.0) for _tensor in kv_tensors_src]

        start_time = time.time()
        error_code = connector_src.write_blocks(remote_engine_id, remote_kv_indices, local_kv_indices)
        assert error_code == 0
        trans_time = time.time() - start_time
        print("transfer finish, time:", trans_time)
        print("tensor_src sum:", [_tensor.mean() for _tensor in kv_tensors_src])
        print("tensor_dst sum:", [_tensor.mean() for _tensor in kv_tensors_dst])

    # test read
    [_tensor.mul_(0.0) for _tensor in kv_tensors_dst]
    for i in range(4):
        [_tensor.add_(1.0) for _tensor in kv_tensors_dst]

        start_time = time.time()
        error_code = connector_src.read_blocks(remote_engine_id, remote_kv_indices, local_kv_indices)
        assert error_code == 0
        trans_time = time.time() - start_time
        print("transfer finish, time:", trans_time)
        print("tensor_src sum:", [_tensor.mean() for _tensor in kv_tensors_src])
        print("tensor_dst sum:", [_tensor.mean() for _tensor in kv_tensors_dst])
