## Running nccl-tests on fep without MPI

Currently, running `nccl-tests` on fep is only possible on a single node.
To run on multiple nodes at the same time, we need to build `nccl-tests` with MPI
support, which can be easily done. The issue is that we cannot allocate more
than one node in the same job due to permission issues (`AssocMaxNodePerJobLimit`).

In order for MPI to work, the two nodes have to be requested within the same
job. The workaround is to get two distinct sessions on two separate nodes and run
the tests this way. Unfortunately, `nccl-tests` relies on MPI to do the handshake
between the nodes, so we have to do this ourselves.

The idea is pretty simple: the master node creates a unique id and broadcasts it.
The worker nodes will know the ip and the port for the master and will initiate
the communication. Everything else works as usual.

This is the patch applied to `common.cu` from `nccl-tests`:
```
diff --git a/src/common.cu b/src/common.cu
index c54684e..ae910ec 100644
--- a/src/common.cu
+++ b/src/common.cu
@@ -19,6 +19,11 @@
 #include "util.h"
 #include "../verifiable/verifiable.h"
 
+#include <sys/socket.h>
+#include <netinet/in.h>
+#include <arpa/inet.h>
+#include <unistd.h>
+
 #pragma weak ncclCommWindowRegister
 #pragma weak ncclCommWindowDeregister
 #pragma weak ncclDevCommCreate
@@ -103,6 +108,10 @@ static int report_timestamps = 0;
 static int deviceImpl = 0;
 int memory_report = 0;
 
+int world_size = 1, world_rank = 0;
+const char* master_ip = "127.0.0.1";
+int master_port = 23456;
+
 int deviceCtaCount = 16; // Default number of CTAs for device implementation
 
 // Report average iteration time: (0=RANK0,1=AVG,2=MIN,3=MAX)
@@ -120,6 +129,43 @@ enum output_file_type_t {
   UNSPECIFIED_FILE_OUTPUT
 };
 
+// Helper: Broadcast ncclUniqueId via TCP sockets
+static void tcp_broadcast_nccl_id(ncclUniqueId* id, int rank, int world_size, const char* master_ip, int master_port) {
+  if (rank == 0) {
+    // Listen and send ncclUniqueId to all other ranks
+    int listen_fd = socket(AF_INET, SOCK_STREAM, 0);
+    struct sockaddr_in addr;
+    addr.sin_family = AF_INET;
+    addr.sin_addr.s_addr = INADDR_ANY;
+    addr.sin_port = htons(master_port);
+    bind(listen_fd, (struct sockaddr*)&addr, sizeof(addr));
+    listen(listen_fd, world_size-1);
+
+    for (int i = 1; i < world_size; ++i) {
+      int conn_fd = accept(listen_fd, NULL, NULL);
+      write(conn_fd, id, sizeof(ncclUniqueId));
+      close(conn_fd);
+    }
+    close(listen_fd);
+  } else {
+    // Connect to master and receive ncclUniqueId
+    int sock_fd = socket(AF_INET, SOCK_STREAM, 0);
+    struct sockaddr_in addr;
+    addr.sin_family = AF_INET;
+    addr.sin_port = htons(master_port);
+    inet_pton(AF_INET, master_ip, &addr.sin_addr);
+    // Retry until master is ready
+    while (connect(sock_fd, (struct sockaddr*)&addr, sizeof(addr)) < 0) usleep(10000);
+    int received = 0;
+    while (received < (int)sizeof(ncclUniqueId)) {
+      int r = read(sock_fd, ((char*)id)+received, sizeof(ncclUniqueId)-received);
+      if (r <= 0) break;
+      received += r;
+    }
+    close(sock_fd);
+  }
+}
+
 // Return pointer to extension in `path` if one is found. An extension
 // is the last `.` in the `path`, if there is no `/` following the `.`
 // and there are characters after `.`.
@@ -965,6 +1011,10 @@ int main(int argc, char* argv[], char **envp) {
     {"device_implementation", required_argument, 0, 'D'},
     {"device_cta_count", required_argument, 0, 'V'},
     {"memory", required_argument, 0, 'M'},
+    {"world", required_argument, 0, 1001},
+    {"rank", required_argument, 0, 1002},
+    {"master_ip", required_argument, 0, 1003},
+    {"master_port", required_argument, 0, 1004},
 
     {"help", no_argument, 0, 'h'},
     {}
@@ -1116,6 +1166,10 @@ int main(int argc, char* argv[], char **envp) {
           return -1;
 	}
         break;
+      case 1001: world_size = atoi(optarg); break;
+      case 1002: world_rank = atoi(optarg); break;
+      case 1003: master_ip = optarg; break;
+      case 1004: master_port = atoi(optarg); break;
       case 'h':
       default:
         if (c != 'h') printf("invalid option '%c'\n", c);
@@ -1212,7 +1266,7 @@ static bool parseInt(char *s, int *num) {
 #endif
 
 testResult_t run() {
-  int totalProcs = 1, proc = 0, ncclProcs = 1, ncclProc = 0, color = 0;
+  int totalProcs = world_size, proc = world_rank, ncclProcs = world_size, ncclProc = world_rank, color = 0;
   int localRank = 0;
   char hostname[1024];
   getHostName(hostname, 1024);
@@ -1284,6 +1338,10 @@ testResult_t run() {
   if (ncclProc == 0) {
     NCCLCHECK(ncclGetUniqueId(&ncclId));
   }
+
+  if (totalProcs > 1) {
+    tcp_broadcast_nccl_id(&ncclId, ncclProc, ncclProcs, master_ip, master_port);
+  }
 #ifdef MPI_SUPPORT
   MPI_Bcast(&ncclId, sizeof(ncclId), MPI_BYTE, 0, mpi_comm);
   MPI_Barrier(MPI_COMM_WORLD); // Ensure Bcast is complete for HCOLL

```

Now we just compile the code normally:
```
export LD_LIBRARY_PATH=/path/to/nccl:$LD_LIBRARY_PATH
make NCCL_HOME=/path/to/nccl
```

Example all reduce:

```
#master
./build/all_reduce_perf --world 2 --rank 0 --master_ip 172.33.12.2 --master_port 23456 -b 8 -e 1G -f 2 -g 1

# worker
./build/all_reduce_perf --world 2 --rank 1 --master_ip 1.2.3.4 --master_port 23456 -b 8 -e 1G -f 2 -g 1
```

Newly added parameters description:
- `world`: number of nodes
- `rank`: rank of the node 
- `master_ip`: ip of the master node 
- `master_port`: port where the server runs on the master 
