import uuid
import time
import logging
import msgspec
from typing import List, Tuple
from collections import defaultdict
import torch
import numpy as np
from nixl._api import nixl_agent as NixlWrapper
from utils import get_tensor_device_id
from connector_metada import ConnectorArgs, WorkerKVTransMeta, KVTransMeta

logger = logging.getLogger(__name__)

"""
Adapted from vllm/distributed/device_communicators/nixl.py of nvidia dynamo-vllm

currently we only support same TP size between prefill and decoding
and transfer of same GPU rank between prefill and decoding
the block_len of P and D must be the same
the tp_size of P and D must be the same
PP (pipeline parallelism) currently not supported
"""

# if True, only create one handle for all layers and all key anv value blocks
# if False, create key, value of each layer independently, thus total 2 * layer_num handles
# seems True is faster for non continous blocks, while False is faster for continous blocks
CREATE_ONE_XFER_HANDLE = True


class DynamoNixlConnector:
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
        self.metadata = WorkerKVTransMeta()
        self.kv_type = connector_args.kv_type

        self.nixl_wrapper = NixlWrapper(str(uuid.uuid4()), None)

        self._registered_descs = []

        # self and remote transfer handle
        self.self_xfer_handle = None
        self.remote_xfer_handle = defaultdict(dict)

        self.remote_agents = {}
        self.remote_metadatas = {}

    def __del__(self):
        self.shutdown()

    def shutdown(self):
        print("begin shutdown")
        for descs_list in self._registered_descs:
            self.nixl_wrapper.deregister_memory(descs_list)

        for agent_names in self.remote_agents.values():
            for agent_name in agent_names:
                self.nixl_wrapper.remove_remote_agent(agent_name)

        self.nixl_wrapper.release_dlist_handle(self.self_xfer_handle)

        # to do: fix this
        # for dst_xfer_side_handles in self.remote_xfer_handle.values():
        #     for dst_xfer_side_handle in dst_xfer_side_handles.values():
        #         self.nixl_wrapper.delete_xfer_side(dst_xfer_side_handle)

    @property
    def agent_name(self):
        return self.nixl_wrapper.name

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

    def get_plugin_list(self):
        return self.nixl_wrapper.get_plugin_list()

    def get_agent_metadata(self):
        return self.nixl_wrapper.get_agent_metadata()

    def update_agent_metadata(self):
        # agent_metadata is different before and after register_kv_caches
        # must be used after register_kv_caches
        self.metadata.agent_metadata = self.get_agent_metadata()

    def register_kv_caches(self, kv_caches: List[torch.Tensor]):
        """
        register kv_cache of this worker
            kv_caches: kv_caches of this tp_worker.
            kv_caches is List[torch.Tensor], the shape is [2, block_num, block_size, num_heads, head_dim]
            num_heads is max(num_key_value_heads // tp_size, 1)
        Note the VLLM pack key and value cache of each layer in one tensor, while sglang use two tensors
        To do:
            maybe we need register a output_id tensor. And potentially output hidden tensor for speculative decoding
        """
        if self.kv_type == "Dense":
            self.register_kv_caches_dense(kv_caches)
        elif self.kv_type == "DeepSeek_MLA":
            self.register_kv_caches_mla(kv_caches)
        else:
            raise ValueError(f"unsupported kv_type {self.kv_type}")

        self.update_agent_metadata()
        logger.info(f"finish register_kv_caches")

    def register_kv_caches_dense(self, kv_caches: List[torch.Tensor]):
        """
        register kv_cache of this worker
            kv_caches: kv_caches of this tp_worker.
            kv_caches is List[torch.Tensor], the shape is [2, block_num, block_size, num_heads, head_dim]
            num_heads is max(num_key_value_heads // tp_size, 1) for each tp worker
        Note the VLLM pack key and value cache of each layer in one tensor, while sglang use two tensors
        """
        shape = kv_caches[0].shape
        dtype = kv_caches[0].dtype
        device = kv_caches[0].device
        logger.info(f"begin register_kv_caches_dense, num:{len(kv_caches)}, {shape=}, {dtype=}, {device=}")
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

        kv_cache_size = kv_caches[0].numel() * kv_caches[0].element_size()
        kv_base_addrs = []
        caches_data = []
        for key_cache, value_cache in kv_caches:
            base_addr = key_cache.data_ptr()
            # Note key, value use one packed tensor in VLLM
            caches_data.append((base_addr, kv_cache_size, self.metadata.kv_device_id, ""))
            kv_base_addrs.append((key_cache.data_ptr(), value_cache.data_ptr()))
        self.metadata.kv_base_addrs = kv_base_addrs

        descs = self.nixl_wrapper.get_reg_descs(caches_data, self.metadata.mem_type)
        logger.debug(f"Registering descs: {caches_data}")
        self.nixl_wrapper.register_memory(descs)
        self._registered_descs.append(descs)

    def register_kv_caches_mla(self, kv_caches: List[torch.Tensor]):
        """
        register kv_cache of this worker
            kv_caches: kv_caches of this tp_worker.
            kv_caches is List[torch.Tensor], the shape is [2, block_num, block_size, num_heads, head_dim]
            num_heads is max(num_key_value_heads // tp_size, 1) for each tp worker
        Note the VLLM pack key and value cache of each layer in one tensor, while sglang use two tensors
        """
        shape = kv_caches[0].shape
        dtype = kv_caches[0].dtype
        device = kv_caches[0].device
        logger.info(f"begin register_kv_caches_dense, num:{len(kv_caches)}, {shape=}, {dtype=}, {device=}")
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

        kv_cache_size = kv_caches[0].numel() * kv_caches[0].element_size()
        kv_base_addrs = []
        caches_data = []
        for _tensor in kv_caches:
            base_addr = _tensor.data_ptr()
            # Note key, value use one packed tensor in VLLM
            caches_data.append((base_addr, kv_cache_size, self.metadata.kv_device_id, ""))
            kv_base_addrs.append((base_addr, 0))
        self.metadata.kv_base_addrs = kv_base_addrs

        descs = self.nixl_wrapper.get_reg_descs(caches_data, self.metadata.mem_type)
        logger.debug(f"Registering descs: {caches_data}")
        self.nixl_wrapper.register_memory(descs)
        self._registered_descs.append(descs)

    def _prep_xfer_dlist(self, agent_name, kv_base_addrs, block_num, kv_device_id, mem_type):
        """
        register all key, value cache block for all layers, only create one handle for all layers
            agent_name: for self instance, use "", otherwise remote agent_name
            kv_base_addrs: list of (key_cache_addr, value_cache_addr), which is kv cache addr of each layer
        """
        assert mem_type in ["DRAM", "VRAM"]
        if mem_type in ["DRAM"]:
            kv_device_id = 0
        assert len(kv_base_addrs) == self.layer_num

        blocks_data = []
        block_len = self.block_len
        # register key and value per cache block and per layer
        for layer_id in range(self.layer_num):
            for kv_addr in kv_base_addrs[layer_id]:
                # second addr is 0 for MLA
                if not kv_addr:
                    continue
                for block_id in range(block_num):
                    block_offset = block_id * block_len
                    blocks_data.append((kv_addr + block_offset, block_len, kv_device_id))
        # blocks_data format is layer x [key_blocks + value_blocks]
        print(f"total registered memory block num: {len(blocks_data)}")
        descs = self.nixl_wrapper.get_xfer_descs(blocks_data, mem_type)
        xfer_handle = self.nixl_wrapper.prep_xfer_dlist(agent_name, descs)
        return xfer_handle

    def prep_self_xfer_dlist(self):
        self.self_xfer_handle = self._prep_xfer_dlist("", self.metadata.kv_base_addrs, self.metadata.block_num,
                                                      self.metadata.kv_device_id, self.metadata.mem_type)

    def _check_remote_metadata(self, nixl_metadata: KVTransMeta):
        if nixl_metadata.tp_size != self.tp_size:
            raise ValueError(f"nixl_metadata.tp_size {nixl_metadata.tp_size} != local tp_size {self.tp_size}")

        remote_layer_num = nixl_metadata.workers_metadata[0].layer_num
        remote_block_len = nixl_metadata.workers_metadata[0].block_len

        if remote_layer_num != self.layer_num:
            raise ValueError(f"remote_layer_num {remote_layer_num} != local layer_num {self.layer_num}")
        if remote_block_len != self.block_len:
            raise ValueError(f"remote_block_len {remote_block_len} != local block_len {self.block_len}")

    def add_remote_metadata(self, nixl_metadata: KVTransMeta):
        self._check_remote_metadata(nixl_metadata)

        engine_id = nixl_metadata.engine_id
        self.remote_metadatas[engine_id] = nixl_metadata

        agent_names = []
        for worker_meta in nixl_metadata.workers_metadata:
            agent_name = self.nixl_wrapper.add_remote_agent(worker_meta.agent_metadata)
            agent_names.append(agent_name)
        self.remote_agents[engine_id] = agent_names

        if self.self_xfer_handle is None:
            self.prep_self_xfer_dlist()

        tp_rank = self.tp_rank

        # currently only support same TP size
        self.remote_xfer_handle[engine_id][tp_rank] = self._prep_xfer_dlist(
            agent_name=self.remote_agents[engine_id][tp_rank],
            kv_base_addrs=nixl_metadata.workers_metadata[tp_rank].kv_base_addrs,
            block_num=nixl_metadata.workers_metadata[tp_rank].block_num,
            kv_device_id=nixl_metadata.workers_metadata[tp_rank].kv_device_id,
            mem_type=nixl_metadata.workers_metadata[tp_rank].mem_type)

    def generate_all_transfer_ids(self, block_ids: List[int], block_num: int, layer_num: int) -> List[int]:
        """
        generate all transfer id for both key and vlaue kv cache block ids for all layers
        """
        if self.kv_type == "Dense":
            kv_num = 2
            key_block_ids = np.array(block_ids)
            value_block_ids = key_block_ids + block_num
            kv_block_ids = np.concatenate((key_block_ids, value_block_ids))
        elif self.kv_type == "DeepSeek_MLA":
            kv_num = 1
            kv_block_ids = np.array(block_ids)
        else:
            raise ValueError(f"unsupported kv_type {self.kv_type}")

        kv_block_ids_layers = []
        for i in range(layer_num):
            kv_block_ids_layers.append(kv_block_ids + i * kv_num * block_num)  # 2 is key + value

        all_trans_block_ids = np.concatenate(kv_block_ids_layers)
        all_trans_block_ids = [int(elem) for elem in all_trans_block_ids]
        return all_trans_block_ids

    def transfer_data(self, method, remote_engine_id, remote_block_ids, local_block_ids):
        """
        method: "READ" or "WRITE"
        transfer is based on index created by _prep_xfer_dlist
        """
        assert method in ["READ", "WRITE"]
        local_xfer_handle = self.self_xfer_handle
        remote_xfer_handle = self.remote_xfer_handle[remote_engine_id][self.tp_rank]

        if len(remote_block_ids) != len(local_block_ids):
            raise ValueError(f"remote_block_ids num {len(remote_block_ids)} != local_block_ids num {len(local_block_ids)}")

        metadata = self.remote_metadatas[remote_engine_id]
        remote_block_num = metadata.workers_metadata[self.tp_rank].block_num

        # Note we need transfer both key and value cache of the same block id for all layers
        local_indices = self.generate_all_transfer_ids(local_block_ids, self.block_num, self.layer_num)
        remote_indices = self.generate_all_transfer_ids(remote_block_ids, remote_block_num, self.layer_num)
        # print("local_indices:", local_indices)
        # print("remote_indices:", remote_indices)

        handle = self.nixl_wrapper.make_prepped_xfer(method,
                                                     local_xfer_handle, local_indices,
                                                     remote_xfer_handle, remote_indices,
                                                     "")

        status = self.nixl_wrapper.transfer(handle)
        if status not in ["PROC", "DONE"]:
            logger.error(f"write_blocks faild, remote_engine_id={self.engine_id}, {remote_engine_id=}, {remote_block_ids=}, {local_block_ids=}")
        return handle

    def read_blocks(self, remote_engine_id, remote_block_ids, local_block_ids):
        return self.transfer_data("READ", remote_engine_id, remote_block_ids, local_block_ids)

    def write_blocks(self, remote_engine_id, remote_block_ids, local_block_ids):
        """
        to do:
        sort remote_block_ids/local_block_ids
        merge block ids of several request
        avoid transfer remote_block_ids that have been cached in remote
        """
        return self.transfer_data("WRITE", remote_engine_id, remote_block_ids, local_block_ids)

    def get_transfer_status(self, handle):
        """
        handle: a handle or a list of handle
        status: "DONE", "PROC", "ERR".
        """
        if not isinstance(handle, (list, tuple)):
            return self.nixl_wrapper.check_xfer_state(handle)

        # in case of handle is a list
        all_status = [self.nixl_wrapper.check_xfer_state(_handle) for _handle in handle]
        if "PROC" in all_status:
            return "PROC"
        elif "ERR" in all_status:
            return "ERR"
        return "DONE"


if __name__ == "__main__":
    import msgspec

    # kv_type = "Dense"
    # layer_num = 1
    # num_gpu_blocks = 4
    # block_size = 1
    # num_kv_heads = 4
    # head_size = 128
    # kv_shape = [2, num_gpu_blocks, block_size, num_kv_heads, head_size]

    kv_type = "DeepSeek_MLA"
    layer_num = 61
    num_gpu_blocks = 256
    block_size = 64
    kv_hidden = 576
    kv_shape = [num_gpu_blocks, block_size, kv_hidden]

    kv_tensors_src = [torch.zeros(*kv_shape).to(torch.float16).to("cuda:0") for i in range(layer_num)]
    kv_tensors_dst = [torch.zeros(*kv_shape).to(torch.float16).to("cuda:1") for i in range(layer_num)]
    print("tensor_dst sum:", kv_tensors_dst[0].sum())

    connector_args_src = ConnectorArgs()
    connector_args_src.engine_id = str(uuid.uuid4())
    connector_args_src.tp_size = 1
    connector_args_src.kv_type = kv_type

    connector_args_dst = ConnectorArgs()
    connector_args_dst.engine_id = str(uuid.uuid4())
    connector_args_dst.tp_size = 1
    connector_args_dst.kv_type = kv_type

    connector_src = DynamoNixlConnector(connector_args_src, tp_rank=0)
    connector_dst = DynamoNixlConnector(connector_args_dst, tp_rank=0)

    print("begin register_kv_caches")
    connector_src.register_kv_caches(kv_tensors_src)
    connector_dst.register_kv_caches(kv_tensors_dst)
    print("finish register_kv_caches")
    print("connector_src agent_name:", connector_src.agent_name)
    print("connector_dst agent_name:", connector_dst.agent_name)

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
        handle = connector_src.write_blocks(remote_engine_id, remote_kv_indices, local_kv_indices)
        while connector_src.get_transfer_status(handle) != "DONE":
            time.sleep(0.01/1000)
            trans_time = time.time() - start_time
            if trans_time > 5:
                raise ValueError("time out")
        status = connector_src.get_transfer_status(handle)
        print("status:", status)
        trans_time = time.time() - start_time
        print("transfer finish, time:", trans_time)
        print("tensor_src sum:", [_tensor.mean() for _tensor in kv_tensors_src])
        print("tensor_dst sum:", [_tensor.mean() for _tensor in kv_tensors_dst])

    # test read
    [_tensor.mul_(0.0) for _tensor in kv_tensors_dst]
    for i in range(4):
        [_tensor.add_(1.0) for _tensor in kv_tensors_dst]

        start_time = time.time()
        handle = connector_src.read_blocks(remote_engine_id, remote_kv_indices, local_kv_indices)
        while connector_src.get_transfer_status(handle) != "DONE":
            time.sleep(0.01/1000)
            trans_time = time.time() - start_time
            if trans_time > 5:
                raise ValueError("time out")
        status = connector_src.get_transfer_status(handle)
        print("status:", status)
        trans_time = time.time() - start_time
        print("transfer finish, time:", trans_time)
        print("tensor_src sum:", [_tensor.mean() for _tensor in kv_tensors_src])
        print("tensor_dst sum:", [_tensor.mean() for _tensor in kv_tensors_dst])
