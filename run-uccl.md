# Running uccl on fep

In order to run uccl on fep, we need to use Apptainer to first build it and then
to have a compatible environment to run it. In the uccl repository, this is done
using a build script that creates a container based on a predefined Dockerfile
where it builds uccl and then installs it on the host.

We will use `uccl.def` to build our environment based on the Dockerfile for cuda.
The README explains how to build the container and run a shell in it.
We need powerful resources both to be able to build our apptainer environment 
and uccl faster, but also to be able to run uccl:
```bash
srun --partition=dgxh100 --gres gpu:2 --cpus-per-task=20 --mem=64G  --pty bash
```

The current focus is to run p2p with uccl. To do this, after we obtained a shell
in our container, we have to build the p2p module:
```bash
cd uccl
cd p2p
make clean && make -j$(nproc)
cd ..

mkdir -p uccl
mkdir -p uccl/lib
cp p2p/p2p.*.so uccl/
cp p2p/collective.py uccl/
cp p2p/transfer.py uccl/
cp p2p/utils.py uccl/

python3 -m build

auditwheel repair dist/uccl-*.whl --exclude "libtorch*.so" --exclude "libc10*.so" --exclude "libibverbs.so.1" --exclude "libcudart.so.12" --exclude "libamdhip64.so.*" -w /io/wheelhouse-cuda

python3 -m pip install /io/wheelhouse-cuda/uccl-0.0.1.post4-py3-none-manylinux_2_35_x86_64.whl
```

This bit is extracted from the build script. As this container is both the place
we build and run uccl, we can execute this script once we enter the container.
The container internal files will reset after we exit it, so upon starting a new
one, our last uccl build will still be there, but we have to reinstall it with
the last command from the script.

## Post installation
After successfuly building uccl, now it should be easy to run it. Under `p2p/tests`
directory in uccl, we have a couple of tests that we can run to see how uccl works.
Running `test_engine_read.py` or any other test will fail with an error thrown
by the `p2p` module, more precisely by the C++ code underneath.
The error `ibv_create_cq_ex failed` was thrown due to not being able to create
the completion queue required for RDMA communication and returning `NULL`, thus
failing a later check and raising this exception.

The issue here was caused by a memory limitaion, which can be solved with:
```bash
ulimit -l unlimited
```

With this out of the way, the p2p engine necessary for the communication is created
successfuly, but another issue arises: the communication over IP takes into
consideration only IPv4 addresses, but on fep the interfaces have IPv6 addresses
associated:
```
P2P listening on port 35027
Engine initialized for GPU 0
UDS socket initialized at /tmp/uccl_gpu_0.sock
Endpoint initialized successfully
Attempting to connect to fe80::a288:c203:4e:26a4:0 via port 41853
F1120 13:52:29.680915 1362717 util.h:739] Check failed: inet_pton(2, ip.c_str(), &(sa.sin_addr)) != 0 
```

As we cannot asign IPv4 addresses to these interfaces, we would have to modify uccl to support IPv6.

## Understanding the infrastructure
Before hitting the IPv6 issue described above, uccl discovers the following devices:
```
Found 2 GPUs (get_gpu_cards, ordered by GPU rank):
	GPU 0: /sys/devices/pci0000:15/0000:15:01.0/0000:16:00.0/0000:17:02.0/0000:19:00.0/0000:1a:00.0/0000:1b:00.0
	GPU 1: /sys/devices/pci0000:3d/0000:3d:01.0/0000:3e:00.0/0000:3f:02.0/0000:41:00.0/0000:42:00.0/0000:43:00.0

Found 4 RDMA NICs (get_rdma_nics + NCCL_IB_HCA filter, ordered by dev_idx in rdma_ctl->devices_[]):
	RDMA NIC mlx5_4: /sys/devices/pci0000:4c/0000:4c:01.0/0000:4d:00.0/0000:4e:00.0/0000:4f:00.0, dev_idx: 0
	RDMA NIC mlx5_5: /sys/devices/pci0000:5b/0000:5b:01.0/0000:5c:00.0/0000:5d:00.0/0000:5e:00.0, dev_idx: 1
	RDMA NIC mlx5_10: /sys/devices/pci0000:cb/0000:cb:01.0/0000:cc:00.0/0000:cd:00.0/0000:ce:00.0, dev_idx: 2
	RDMA NIC mlx5_11: /sys/devices/pci0000:d9/0000:d9:01.0/0000:da:00.0/0000:db:00.0/0000:dc:00.0, dev_idx: 3
Detected best GPU-NIC mapping: 
	GPU 0 -> NIC mlx5_4, dev_idx: 0
	GPU 1 -> NIC mlx5_5, dev_idx: 1
```

As described in the beginnig of the document, we are running on the partition
dgxh100 with 2 GPUs.

Nvidia DGHX100 is a system built for AI infrastructure and workloads, containing
8 NVIDIA H100 Tensor Core GPUs. There are two networking modules in this system,
each containing 4 ConnectX-7 networking cards that support Infiniband/Ethernet.
There are 4 OSFP ports, each providing connectivity to 2 ConnectX-7 cards via
DensiLink cables. This can be seen in the figure below:

![](./assets/dgx-h100-storage-nw.png)

The following table[1] shows the mapping between ports and GPUs:
| Port     | ConnectX Device | Network Module/CPU | GPU | Default   | RDMA    |
|----------|-----------------|-------------------|-----|-----------|---------|
| OSFP1P1  | CX0             | 1                 | 7   | ibp220s0  | mlx5_11 |
| OSFP1P2  | CX1             | 1                 | 4   | ibp154s0  | mlx5_6  |
| OSFP2P1  | CX2             | 1                 | 6   | ibp206s0  | mlx5_10 |
| OSFP2P2  | CX3             | 1                 | 5   | ibp192s0  | mlx5_9  |
| OSFP3P1  | CX2             | 0                 | 2   | ibp79s0   | mlx5_4  |
| OSFP3P2  | CX3             | 0                 | 1   | ibp64s0   | mlx5_3  |
| OSFP4P1  | CX0             | 0                 | 3   | ibp94s0   | mlx5_5  |
| OSFP4P2  | CX1             | 0                 | 0   | ibp24s0   | mlx5_0  |

Looking at the RDMA NICs uccl discovered, it looks like we got GPUs 2 and 3 of the
system (even though their device ids are 0 and 1 as we techincally have only 2 GPUs). 


[1]: https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html