**Transfer connectors** 

MooncakeConnector

DynamoNixlConnector



**Test examples**

intra-node or inter node transfer test:

in remote node, run:

python nixl_remote_wait_write.py

in local node, run:

python nixl_local_write.py

same for mooncake.



To use mooncake, first install mooncake transfer engine:

```bash
pip install mooncake-transfer-engine
```

To use nixl, currently need use prepared nixl docker image for dynamo.

