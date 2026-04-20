import time
import copy
import uuid
import torch
import etcd3
import msgspec
import numpy as np
from nixl_connector import DynamoNixlConnector
from connector_metada import ConnectorArgs, KVTransMeta


kv_type = "Dense"
layer_num = 1
num_gpu_blocks = 256
block_size = 1
num_kv_heads = 1
head_size = 10240
kv_shape = [2, num_gpu_blocks, block_size, num_kv_heads, head_size]

# kv_type = "DeepSeek_MLA"
# layer_num = 61
# num_gpu_blocks = 8556
# block_size = 64
# kv_hidden = 576
# kv_shape = [num_gpu_blocks, block_size, kv_hidden]

print(f"kv_shape: {kv_shape}, layer_num:{layer_num}")

kv_tensors_src = [torch.zeros(*kv_shape).to(torch.float16).to("cuda:0") for i in range(layer_num)]
print("total tensor bytes:", layer_num * kv_tensors_src[0].numel() * kv_tensors_src[0].element_size())

connector_args_src = ConnectorArgs()
connector_args_src.engine_id = str(uuid.uuid4())
connector_args_src.tp_size = 1
connector_args_src.kv_type = kv_type

connector_src = DynamoNixlConnector(connector_args_src, tp_rank=0)
connector_src.register_kv_caches(kv_tensors_src)
print("connector_src agent_name:", connector_src.agent_name)

meta_key = 'decoding_metadata'
etcd_ip = '10.213.0.3'
etcd = etcd3.client(host=etcd_ip, port=2379)
value = etcd.get(meta_key)[0]
assert value is not None

metadata_dst = msgspec.msgpack.decode(value, type=KVTransMeta)
# print("get remote metadata_dst:", metadata_dst)
connector_src.add_remote_metadata(metadata_dst)

remote_block_num = metadata_dst.workers_metadata[0].block_num

assert remote_block_num >= num_gpu_blocks

local_kv_indices = list(range(remote_block_num))
remote_kv_indices = list(range(remote_block_num))

# trans_block = 256
# assert num_gpu_blocks >= trans_block

# local_kv_indices = list(range(trans_block))
# remote_kv_indices = list(range(trans_block))

# low_th = 0
# high_th = min(trans_block, num_gpu_blocks - 1)
# local_kv_indices = np.random.uniform(low=low_th, high=high_th, size=trans_block*10).astype("int64")
# local_kv_indices = [int(elem) for elem in local_kv_indices]
# local_kv_indices = list(set(local_kv_indices))[:trans_block]
# local_kv_indices = list(sorted(local_kv_indices))
# remote_kv_indices = copy.copy(local_kv_indices)

print("trans_block:", len(local_kv_indices))
remote_engine_id = metadata_dst.engine_id

# test read
for i in range(4):
    start_time = time.time()
    handle = connector_src.read_blocks(remote_engine_id, remote_kv_indices, local_kv_indices)
    while connector_src.get_transfer_status(handle) != "DONE":
        time.sleep(0.01/1000)
        trans_time = time.time() - start_time
        if trans_time > 5:
            raise ValueError("time out")
    trans_time = time.time() - start_time
    status = connector_src.get_transfer_status(handle)
    print("status:", status)
    print(f"read finish, time: {trans_time * 1000} ms", )
    print("tensor_src sum:", [_tensor.mean() for _tensor in kv_tensors_src])


# test write
for i in range(4):
    [_tensor.add_(1.0) for _tensor in kv_tensors_src]

    trans_time_s = time.time()
    handle = connector_src.write_blocks(remote_engine_id, remote_kv_indices, local_kv_indices)
    wait_time_s = time.time()
    while connector_src.get_transfer_status(handle) != "DONE":
        time.sleep(0.01/1000)
        trans_time = time.time() - trans_time_s
        if trans_time > 5:
            raise ValueError("time out")
    trans_time_e = time.time()
    trans_time = trans_time_e - trans_time_s
    status = connector_src.get_transfer_status(handle)
    print("status:", status)
    assert status == "DONE"
    print(f"write finish, time: {trans_time * 1000} ms, wait time: {(trans_time_e - wait_time_s) * 1000}")
    print("tensor_src sum:", [_tensor.mean() for _tensor in kv_tensors_src])
    time.sleep(1)
