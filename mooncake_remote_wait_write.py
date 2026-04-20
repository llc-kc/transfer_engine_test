import time
import uuid
import torch
import etcd3
import msgspec
import numpy as np
from mooncake_connector import MooncakeConnector
from connector_metada import ConnectorArgs, KVTransMeta
from utils import get_local_ip_by_remote

# kv_type = "Dense"
# layer_num = 1
# num_gpu_blocks = 10240
# block_size = 1
# num_kv_heads = 4
# head_size = 128
# kv_shape = [2, num_gpu_blocks, block_size, num_kv_heads, head_size]

kv_type = "DeepSeek_MLA"
layer_num = 61
num_gpu_blocks = 8556
block_size = 64
kv_hidden = 576
kv_shape = [num_gpu_blocks, block_size, kv_hidden]

print(f"kv_shape: {kv_shape}, layer_num:{layer_num}")

kv_tensors_dst = [torch.ones(*kv_shape).to(torch.float16).to("cuda:0") for i in range(layer_num)]
print("total tensor bytes:", layer_num * kv_tensors_dst[0].numel() * kv_tensors_dst[0].element_size())

hostname = get_local_ip_by_remote()
ib_device = "mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7"
print("hostname:", hostname)
print("ib_device:", ib_device)

connector_args_dst = ConnectorArgs()
connector_args_dst.engine_id = str(uuid.uuid4())
connector_args_dst.tp_size = 1
connector_args_dst.hostname = hostname
connector_args_dst.ib_device = ib_device
connector_args_dst.kv_type = kv_type

connector_dst = MooncakeConnector(connector_args_dst, tp_rank=0)
connector_dst.register_kv_caches(kv_tensors_dst)

metadata_dst = KVTransMeta()
metadata_dst.engine_id = connector_dst.engine_id
metadata_dst.tp_size = 1
metadata_dst.workers_metadata = [connector_dst.metadata]
print("metadata_dst:", metadata_dst)

meta_key = 'decoding_metadata'
etcd_ip = '10.213.0.3'
etcd = etcd3.client(host=etcd_ip, port=2379)
etcd.put(meta_key, msgspec.msgpack.encode(metadata_dst))
value = etcd.get(meta_key)[0]
assert value is not None

print("begin wait updated by remote write")
mean_sum_last = -1
while True:
    tensor_means = [_tensor.mean() for _tensor in kv_tensors_dst]
    mean_sum = np.sum([elem.item() for elem in tensor_means])
    if mean_sum != mean_sum_last:
        print("tensor_means:", tensor_means)
        # print("kv_tensors_dst:", kv_tensors_dst)
        mean_sum_last = mean_sum
    time.sleep(1)
