import copy
import time
import uuid
import torch
import etcd3
import msgspec
import numpy as np
from mooncake_connector import MooncakeConnector
from connector_metada import ConnectorArgs, KVTransMeta
from utils import get_local_ip_by_remote

kv_type = "Dense"
layer_num = 1
num_gpu_blocks = 256
block_size = 1
num_kv_heads = 1
head_size = 2048
kv_shape = [2, num_gpu_blocks, block_size, num_kv_heads, head_size]

# kv_type = "DeepSeek_MLA"
# layer_num = 61
# num_gpu_blocks = 8556
# block_size = 64
# kv_hidden = 576
# kv_shape = [num_gpu_blocks, block_size, kv_hidden]

print(f"kv_shape: {kv_shape}, layer_num:{layer_num}")

kv_tensors_src = [torch.zeros(*kv_shape).to(torch.float16).to("cuda:7") for i in range(layer_num)]
print("total tensor bytes:", layer_num * kv_tensors_src[0].numel() * kv_tensors_src[0].element_size())

hostname = get_local_ip_by_remote()
ib_device = "mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7"
print("hostname:", hostname)
print("ib_device:", ib_device)

connector_args_src = ConnectorArgs()
connector_args_src.engine_id = str(uuid.uuid4())
connector_args_src.hostname = hostname
connector_args_src.ib_device = ib_device
connector_args_src.tp_size = 1
connector_args_src.kv_type = kv_type

connector_src = MooncakeConnector(connector_args_src, tp_rank=0)
connector_src.register_kv_caches(kv_tensors_src)

meta_key = 'decoding_metadata'
etcd_ip = '10.213.0.3'
etcd = etcd3.client(host=etcd_ip, port=2379)
value = etcd.get(meta_key)[0]
assert value is not None

metadata_dst = msgspec.msgpack.decode(value, type=KVTransMeta)
print("get remote metadata:", metadata_dst)
connector_src.add_remote_metadata(metadata_dst)

remote_engine_id = metadata_dst.engine_id
remote_block_num = metadata_dst.workers_metadata[0].block_num

assert remote_block_num >= num_gpu_blocks

# local_kv_indices = list(range(remote_block_num))
# remote_kv_indices = list(range(remote_block_num))

trans_block = 256
assert num_gpu_blocks >= trans_block

# continous block ids
local_kv_indices = list(range(trans_block))
remote_kv_indices = list(range(trans_block))

# random block ids
# low_th = 0
# high_th = min(trans_block, num_gpu_blocks - 1)
# local_kv_indices = np.random.uniform(low=low_th, high=high_th, size=trans_block*10).astype("int64")
# local_kv_indices = [int(elem) for elem in local_kv_indices]
# local_kv_indices = list(set(local_kv_indices))[:trans_block]
# local_kv_indices = list(sorted(local_kv_indices))
# remote_kv_indices = copy.copy(local_kv_indices)
print("trans_block:", len(local_kv_indices))

# test read
for i in range(4):
    start_time = time.time()
    error_code = connector_src.read_blocks(remote_engine_id, remote_kv_indices, local_kv_indices)
    assert error_code == 0
    trans_time = time.time() - start_time
    print(f"read finish, time: {trans_time * 1000} ms", )
    print("tensor_src sum:", [_tensor.mean() for _tensor in kv_tensors_src])

# test write
for i in range(4):
    [_tensor.add_(1.0) for _tensor in kv_tensors_src]

    start_time = time.time()
    error_code = connector_src.write_blocks(remote_engine_id, remote_kv_indices, local_kv_indices)
    assert error_code == 0
    trans_time = time.time() - start_time
    print(f"write finish, time: {trans_time * 1000} ms")
    print("tensor_src sum:", [_tensor.mean() for _tensor in kv_tensors_src])
    time.sleep(1)
