import etcd3

etcd = etcd3.client()

# etcd = etcd3.client(host='10.213.0.3', port=2379)

value = etcd.get('metadata')[0]
print("metadata:", value)

etcd.put('bar', b'doot')
print("bar:", etcd.get('bar'))

etcd.delete('bar')
print("bar:", etcd.get('bar'))
