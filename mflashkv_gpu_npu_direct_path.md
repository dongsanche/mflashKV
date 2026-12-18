# MFlashKV 的 GPU、NPU 直通方案

本文整理 MFlashKV 的 I/O 引擎如何让 GPU 和 NPU 不经过 CPU，直接读写 NVMe SSD。

依据有两个：MFlashKV 的开源代码（提交 `d9abc9d`）和论文。论文只描述了 GPU 路径，全文没有提到 NPU；NPU 路径只出现在开源代码里，没有公开的性能数据。论文中的所有延迟和吞吐数字都是 GPU 路径的。

本文中的行号都指开源仓库里的文件，路径从仓库根目录算起。

---

## 1. 直通的含义

**直通**是指由加速器芯片上的程序自己完成一次 SSD 读写：构造 NVMe 命令，把命令放进 SSD 的队列，通知 SSD 来取，最后把数据取回自己的显存。整个过程没有 CPU 参与。

| 用 NVMe-oF 读远端的 SSD | MFlashKV 的直通 |
|---|---|
| 应用发起读取，客户端的 CPU 和存储端的 CPU 都要处理 | 加速器上的程序直接构造 NVMe 命令 |
| 客户端经过文件系统和块设备层 | 不经过文件系统和块设备层，直接按 4 KiB 块号读写 |
| 数据先进入存储端主机内存，再由存储端软件交给 SSD | SSD 把数据放进内存里的数据槽，加速器自己来取 |
| 存储端的 CPU 要处理每一个请求 | 存储端的 CPU 只在初始化时参与 |

直通由三部分配合实现：

1. **SSD 一端的目标模块**：一个 Linux 内核模块，它接管 SSD 控制器，创建 NVMe 队列，并把队列开放给加速器访问。
2. **GPU 一端的程序**：GPU 上的线程直接驱动网卡，通过 RDMA 访问 SSD 一端的队列。
3. **NPU 一端的程序**：NPU 上的 AI 核直接驱动 NPU 自带的 UDMA 搬运引擎，访问同一套队列。

```mermaid
flowchart LR
    subgraph INIT["初始化阶段，CPU 参与"]
        TCPU["SSD 主机上的 CPU<br/>加载目标模块"]
        QUEUES["创建 NVMe 队列和数据槽"]
        REGV["把 5 个区域注册为 RDMA 内存区域"]
        REGU["把 5 个区域注册为 URMA 段"]
        CCPU["加速器一侧的 CPU<br/>建立连接"]
    end
    subgraph RUN["数据路径，CPU 不参与"]
        GPU["GPU 路径<br/>GPU 上的 warp 驱动本地网卡"]
        NPU["NPU 路径<br/>AIV 驱动 UDMA 引擎"]
        REGIONS["SSD 一端的 5 个区域<br/>SQ、CQ、数据槽、两个 doorbell"]
        SSD["SSD 控制器"]
    end

    classDef init fill:#eeeeee,stroke:#999999,color:#333333
    class TCPU,QUEUES,REGV,REGU,CCPU init

    TCPU --> QUEUES
    QUEUES --> REGV
    QUEUES --> REGU
    CCPU -.->|"建立连接"| GPU
    CCPU -.->|"建立连接"| NPU
    REGV -.->|"开放给"| GPU
    REGU -.->|"开放给"| NPU
    GPU -->|"RDMA 读写"| REGIONS
    NPU -->|"UDMA 读写"| REGIONS
    REGIONS ==>|"取命令"| SSD
    SSD ==>|"写入数据槽"| REGIONS
```

上图是本文各节的总览。第 2 节介绍两种加速器共用的部分，第 3 节和第 4 节分别介绍 GPU 路径和 NPU 路径，第 5 节对比两者。

---

## 2. 两种加速器共用的部分

### 2.1 目标模块接管 SSD

目标模块 `mflashkv_target.ko` 运行在 SSD 所在的主机上，文件是 `target/mflashkv_target.c`。

- **接管控制器**：加载前要先把 SSD 原来的驱动解绑。模块复位控制器，然后用自己的方式创建队列。接管不会格式化或擦除 SSD 上的数据。
- **创建队列**：第 203 到 219 行用 NVMe 的管理命令，为每个队列编号创建一对提交队列和完成队列。
- **只接受指定的 SSD**：第 238 行只接受三家厂商的 SSD，并核对序列号。

### 2.2 每个队列开放的 5 个区域

每个队列对由一条链路（IoLink）独占。GPU 路径和 NPU 路径开放的是同样的 5 个区域，只是登记方式不同。

| 区域 | 在哪里 | 大小 | 加速器可以做什么 |
|---|---|---|---|
| 提交队列（SQ） | 存储端主机内存 | 队列深度 × 64 字节 | 写入 NVMe 命令，回读 |
| 完成队列（CQ） | 存储端主机内存 | 队列深度 × 16 字节 | 只能读 |
| 数据槽 | 存储端主机内存 | 队列深度 × 4 KiB | 读写数据 |
| SQ 的 doorbell | SSD 内部的寄存器 | 4 字节 | 只能写 |
| CQ 的 doorbell | SSD 内部的寄存器 | 4 字节 | 只能写 |

以队列深度 256 为例，SQ 是 16 KiB，CQ 是 4 KiB，数据槽是 1 MiB。

提交队列和完成队列是模块一次分配的一整块内存，SSD 通过 DMA 访问它们（`target/mflashkv_target.c` 第 323 到 326 行）：

```c
q->queues=dma_alloc_coherent(&t->ssd->dev,q->queue_bytes,&q->queues_dma,GFP_KERNEL);
if(!q->queues)return -ENOMEM;
memset(q->queues,0,q->queue_bytes);
q->sq_dma=q->queues_dma;q->cq_dma=q->queues_dma+sq_bytes;
```

两个 doorbell 不是内存。它们是 SSD 上 PCIe 地址空间里的寄存器，每个队列对占两个。

**GPU 路径的登记方式**：`target/transport_verbs.h` 第 151 到 157 行把 5 个区域登记为 RDMA 内存区域，每个区域配一个访问密钥。doorbell 区域正好 4 字节。

**NPU 路径的登记方式**：`target/transport_urma.h` 第 64 到 83 行把 5 个区域登记为 URMA 段。doorbell 的段有一个区别，见 4.6 节。

### 2.3 SSD 怎么搬数据

加速器构造的 NVMe 命令里，数据地址填的是存储端数据槽的 DMA 地址，不是加速器自己的地址（`include/mflashkv/nvme.hpp` 第 67 到 81 行的 `fill_rw`）：

```cpp
cmd.prp1 = dma;
cmd.slba = block * lbas;
cmd.nlb = uint16_t(lbas - 1);
```

所以一次读取的数据走向是：

1. SSD 读到命令后，把数据从闪存搬进存储端内存的数据槽。
2. 加速器再把数据从数据槽取回自己的显存。

存储端没有任何搬运数据的代码。写操作相反：加速器先把数据放进数据槽，SSD 再从数据槽取数据写入闪存。

### 2.4 加速器程序使用的接口

两种加速器使用同一套描述数据结构（`include/mflashkv/batch.hpp`）：

| 结构 | 内容 |
|---|---|
| `IoRequest` | 一个请求：4 KiB 块号、一块显存的地址、本地密钥（NPU 上填 0） |
| `IoBatch` | 一条链路上的一批请求，包含请求数组、显存里的请求个数和结果数组 |
| `IoStatus` | 每个请求的结果，共 5 种 |

结果的 5 种取值：

| 结果 | 含义 |
|---|---|
| `Pending` | 已提交，等待完成 |
| `Success` | 成功 |
| `NvmeError` | SSD 返回错误 |
| `TransportError` | 传输出错、完成记录无效、超时或链路故障 |
| `NotCompleted` | 没有提交，或没有完成 |

每个批次分两个阶段，由两个 kernel 完成：

| 阶段 | 函数 | 做什么 |
|---|---|---|
| 提交 | `submit_batches` | 发出第一批命令后立即返回 |
| 完成 | `finish_batches` | 确认 SSD 已完成，取回数据，填写结果 |

两个阶段之间，加速器可以运行其他计算。一批请求超过队列深度时，提交阶段发出前面的部分，剩下的由完成阶段接着发出。

---

## 3. GPU 方案

### 3.1 组成

| 部分 | 作用 |
|---|---|
| GPU 上的 warp | 每条链路由一个 warp（32 个线程）负责，直接在显存里写网卡的请求 |
| 本地网卡 | 把 warp 写好的请求变成 RDMA 操作发给 SSD 一端 |
| DOCA GPUNetIO | NVIDIA 提供的库，让 GPU 线程能直接操作网卡 |
| 网络或 PCIe | SSD 可以在另一台机器上，通过 RoCEv2 访问；也可以在同一台机器上 |

硬件要求见 `README.md` 第 35 行：Hopper 或更新的 GPU，支持 DOCA GPUNetIO 的 RoCEv2 网卡，以及让网卡直接访问显存的 GPUDirect RDMA 支持。

### 3.2 建立连接

建立连接由两端的 CPU 完成，之后 CPU 退出数据路径。

1. **GPU 一侧建立上下文**：`cuda::create_context` 选择 GPU、本地网卡和地址。
2. **准备链路**：`cuda::prepare_link` 读入 SSD 一端的端点信息，里面包含 5 个区域的地址和密钥。GPU 一侧生成自己的端点信息。
3. **交换端点信息**：两份信息分别保存在 `target.bin` 和 `peer.bin` 里，人工复制到对方机器。
4. **建立连接**：SSD 一端执行 `target_ctl connect`，两端的网卡之间建立一条可靠连接。
5. **激活链路并登记显存**：`cuda::activate_link` 之后，用 `cuda::register_buffer` 登记存放数据的显存。

建立连接时有三处代码值得注意：

- **网卡的队列映射给 GPU**：`src/cuda/host.cc` 第 333 到 336 行把网卡的发送队列、完成队列和 doorbell 映射到显存。
- **GPU 线程直接敲网卡的 doorbell**：第 344 行设置 `DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB`。
- **登记显存**：第 413 行用 `ibv_reg_mr` 登记显存，网卡随后可以直接读写显存。

### 3.3 提交阶段

提交阶段由 `issue` kernel 完成，每条链路一个线程块，每个线程块 32 个线程（`src/cuda/batch_kernels.cu` 第 73 行）。

GPU 一侧的队列深度在编译时选择，可以是 256、512、1024 或 2048，默认是 2048（`src/cuda/Makefile` 第 7 行）。实际使用的深度不超过 SSD 一端导出的深度，一批最多发出“队列深度减 1”条命令。

warp 把三个操作写进网卡的发送队列，然后只敲一次网卡的 doorbell（`src/cuda/rdma.cuh` 第 160 到 174 行的 `publish_nvme_sq`）：

```cpp
enqueue(q, L, true, q->remote.memory.sq, q->state.nvme.sq_tail * 64, sq, q->local.lkey, first * 64,
        false);
if (count > first)
    enqueue(q, L, true, q->remote.memory.sq, 0, sq + first * 64, q->local.lkey, (count - 1) * 64 + 64,
            false);
const uint32_t last_off = ((q->state.nvme.sq_tail + count - 1) % q->remote.nvme.depth) * 64;
auto* backend = q->remote.connection;
enqueue(q, L, false, q->remote.memory.sq, last_off, &backend->ordering_scratch, backend->lkey,
        sizeof(backend->ordering_scratch), false);
enqueue(q, L, true, q->remote.memory.sqdb, 0, &q->local.storage->sq_doorbell_value, q->local.lkey, 4,
        false, true);
ring(q, L);
```

| 顺序 | RDMA 请求 | 大小 | 作用 |
|---|---|---|---|
| 1 | WRITE | 命令条数 × 64 字节 | 把一批 NVMe 命令写进 SQ |
| 2 | READ | 8 字节 | 读回最后一条命令所在位置的前 8 个字节，确认命令已经写好 |
| 3 | WRITE | 4 字节 | 敲 SSD 的 SQ doorbell，带有 fence 标志 |

- **多个命令合并**：一批 NVMe 命令在显存里是连续存放的，所以一次 WRITE 就能全部写入。只有 SQ 在末尾绕回开头时，才拆成两次 WRITE。
- **回读的作用**：读响应回来，说明命令数据已经写好。
- **fence 的作用**：它让网卡等回读的响应回来之后，才发出敲门铃的写入。
- **GPU 不等待**：这三个操作交给网卡后，warp 就返回了。

写操作要在最前面加上 RDMA WRITE，把要写入 SSD 的数据先放进数据槽。

### 3.4 网卡怎样写到 SSD 的 doorbell

doorbell 写入的是 SSD 的寄存器，不经过存储端的内存。

```mermaid
flowchart TB
    GPU["GPU 显存<br/>发出 4 字节的 RDMA WRITE"]
    NIC["GPU 一侧的网卡"]
    NET["RoCEv2 网络"]
    TNIC["SSD 一端的网卡<br/>用密钥查到 doorbell 的地址"]
    SW["PCIe 交换机"]
    DB["SSD 的 doorbell 寄存器"]

    GPU --> NIC
    NIC --> NET
    NET --> TNIC
    TNIC -->|"PCIe 写操作，4 字节"| SW
    SW --> DB
```

SSD 一端的网卡收到数据包后，用密钥查到这 4 个字节对应 doorbell 的地址，再发起一次 PCIe 写操作。这是设备之间直接进行的写入，论文称之为“PCIe peer-to-peer register write”。

论文第 9 节建议把 SSD 接在网卡自己的 PCIe 交换机下面，这样写入不经过 CPU。

### 3.5 完成阶段

完成阶段由 `finish` kernel 完成，主体是 `src/cuda/batch.cuh` 第 190 行起的 `finish_wave`。

1. **读回完成队列**：用 RDMA READ 把 NVMe 完成队列的记录读回显存。
2. **取回数据**：用 RDMA READ 把这一批块的数据从数据槽读回显存。
3. **检查结果**：逐条核对完成记录，给每个请求填上结果（第 94 到 140 行的 `consume_cq`）。
4. **归还完成队列的位置**：用 RDMA WRITE 更新 CQ 的头指针，告诉 SSD 这些记录已经处理过（第 243 到 245 行）。

读数据有两种方式：

| 方式 | 做法 |
|---|---|
| `Fused`（默认） | 读完成队列和读数据放在同一次提交里，之后统一核对 |
| `Pipelined` | 先读完成队列，确认哪些块已经完成，再只读这些块的数据 |

一次 RDMA READ 可以读远端一段连续的区域，并分散写到显存里的多个地址。代码规定一次 READ 最多带 16 个显存地址（`src/cuda/rdma_queue.hpp` 第 6 行的 `kReadSge = 16`），所以读数据按每 16 块分成一个 READ。

### 3.6 每条链路要发出多少请求

下表是一批读请求、数据槽连续时的情况。写操作另加数据 WRITE。

| 阶段 | RDMA 请求 | 个数 |
|---|---|---|
| 提交 | WRITE 命令 | 1 个，SQ 绕回开头时 2 个 |
| 提交 | READ 回读 | 1 个 |
| 提交 | WRITE SQ doorbell | 1 个 |
| 完成 | READ 完成队列 | 1 个，CQ 绕回开头时 2 个 |
| 完成 | READ 数据 | 每 16 块 1 个 |
| 完成 | WRITE CQ doorbell | 1 个 |

例如一批 64 块，各部分的个数是：

- **提交阶段**：3 个 RDMA 请求，GPU 敲 1 次网卡的 doorbell。
- **完成阶段**：读完成队列 1 个，读数据 4 个，写 CQ doorbell 1 个。

CQ doorbell 的 WRITE 排在读请求的后面（`batch.cuh` 第 237 到 246 行）：

- **读请求还没做完时**：它接在读请求后面，由同一个队列按顺序执行，GPU 不等待。
- **读请求已经全部做完时**：它单独发出，GPU 要等网卡确认。

GPU 每发出一串请求，都要等自己的网卡做完。这是由 warp 里编号为 0 的线程查看网卡的完成队列来确认的（`rdma.cuh` 第 136 到 154 行）。

### 3.7 GPU 路径的时序

```mermaid
sequenceDiagram
    autonumber
    participant App as 应用计算 kernel
    participant Issue as issue kernel<br/>每条链路一个 warp
    participant NIC as 本地网卡
    participant TNIC as SSD 一端的网卡
    participant Mem as 存储端内存<br/>SQ、CQ、数据槽
    participant DB as SSD 的 doorbell 寄存器
    participant SSD as SSD 控制器
    participant Fin as finish kernel<br/>每条链路一个 warp

    App->>Issue: submit_batches
    Issue->>NIC: 写好 3 个 RDMA 请求，敲一次网卡的 doorbell
    NIC->>TNIC: RDMA WRITE，一批 NVMe 命令
    TNIC->>Mem: 写入 SQ
    NIC->>TNIC: RDMA READ，回读最后一条命令
    TNIC-->>NIC: 读响应
    NIC->>TNIC: 带 fence 的 RDMA WRITE，4 字节
    TNIC->>DB: PCIe 写 SQ doorbell
    Issue-->>App: 立即返回

    DB->>SSD: 通知取命令
    SSD->>Mem: 读取 SQ 中的命令
    SSD->>Mem: 把数据 DMA 到数据槽，写入 CQ

    Note over App: 应用在这里运行其他计算

    App->>Fin: finish_batches
    Fin->>NIC: 写好读 CQ 和读数据的请求，敲一次网卡的 doorbell
    NIC->>TNIC: RDMA READ，CQ 和数据
    TNIC-->>NIC: 数据
    NIC-->>Fin: GPU 查看网卡的完成队列，确认数据已到显存
    Fin->>Fin: 核对完成记录
    Fin->>NIC: WRITE CQ doorbell，4 字节
    NIC->>TNIC: RDMA WRITE
    TNIC->>DB: PCIe 写 CQ doorbell
    Fin-->>App: 每个请求的结果写入 IoStatus
```

---

## 4. NPU 方案

### 4.1 组成

| 部分 | 作用 |
|---|---|
| AIV | 昇腾芯片上的 AI 向量核，每条链路由一个 AIV 负责 |
| UDMA 引擎 | NPU 自带的数据搬运引擎，由 AIV 直接驱动，负责访问主机内存 |
| CPU 一侧的 URMA 端点 | 由主机上的程序建立，把目标模块登记的 5 个区域开放给 UDMA |
| 目标模块 | 和 GPU 路径是同一个模块，编译时选择 URMA 传输方式 |

AIV 的读写指令只能访问 NPU 显存。主机内存里的 SQ、CQ、数据槽和 SSD 的 doorbell，都要通过 UDMA 引擎去访问。

### 4.2 限制

NPU 路径比 GPU 路径多了几条限制：

| 限制 | 依据 |
|---|---|
| NPU、CPU 的 URMA 设备和 SSD 必须在同一台主机上 | `include/mflashkv/ascend.hpp` 第 31 行的注释，`README.md` 第 81 行 |
| 队列深度固定为 256 | `src/ascend/queue.hpp` 第 6 行 |
| 数据槽只能放在主机内存，不支持放到显存 | `src/ascend/urma_host.cc` 第 12 到 15 行 |
| 目标模块不支持 `hbm` 模式和为每块 SSD 指定网卡的参数 | `target/mflashkv_target.c` 第 553 到 558 行 |

### 4.3 建立连接

建立连接由主机程序调用 `ascend::open_link` 完成（`src/ascend/link.cc` 第 214 到 247 行）：

1. **建立 CPU 一侧的 URMA 端点**：第 55 到 100 行的 `open_cpu`，它开放目标模块登记的区域。
2. **建立 NPU 的 UDMA 队列**：第 102 到 144 行的 `open_npu`，得到 UDMA 的发送队列、完成队列和两个 doorbell 的地址。
3. **让 NPU 导入 CPU 一侧的端点**：第 146 到 197 行的 `import_target`。
4. **把链路信息写进显存**：包括 5 个区域的地址和令牌，之后 AIV 直接使用。

NPU 路径不需要像 GPU 路径那样在两台机器之间复制端点文件，因为两端在同一台主机上，主机程序直接读入端点文件。

### 4.4 两层队列

NPU 路径上有两层队列，每层都有自己的 SQ、CQ 和 doorbell。

| | 第一层，UDMA 的队列 | 第二层，NVMe 的队列 |
|---|---|---|
| 位置 | NPU 显存，doorbell 是 UDMA 引擎的寄存器 | 主机内存，doorbell 是 SSD 的寄存器 |
| SQ 里放什么 | 搬运请求，每条 64 字节 | NVMe 命令，每条 64 字节 |
| 谁写 SQ | AIV 直接写 | UDMA 按搬运请求写入 |
| 谁敲 SQ doorbell | AIV 用 `st_dev` 指令直接写 | UDMA 去写 |
| 谁读 CQ | AIV 直接轮询 | UDMA 拷到 NPU 显存，AIV 检查副本 |
| 谁敲 CQ doorbell | AIV，每取走一条完成项写一次 | AIV 让 UDMA 去写 |

AIV 每访问一次主机内存，都要在第一层队列上发起一次传输，并等 UDMA 的完成队列出现完成项。

### 4.5 提交阶段

提交阶段由 `udma_submit_kernel` 完成，每条链路一个 AIV（`src/ascend/queue_udma.cpp` 第 113 到 120 行）。主体是 `src/ascend/queue_protocol.hpp` 第 26 到 63 行的 `publish`。

| 顺序 | UDMA 传输 | 作用 |
|---|---|---|
| 1 | 写入 SQ | 把一批 NVMe 命令写进 SQ |
| 2 | 回读 SQ | 读回最后一条命令的第一个字 |
| 3 | 写 SQ doorbell | 4 字节 |

这三步和 GPU 路径的三步相同。区别是 GPU 路径把三步连成一串交给网卡，NPU 路径的每一步都是一次单独的传输，要等上一步完成后才做下一步（第 49 到 52 行）：

```cpp
if (!xfer.write_sq(tail, l->staging, first) ||
    (n > first && !xfer.write_sq(0, l->staging + first, n - first)) ||
    !xfer.read_sq_word(nvme::ring_advance(tail, n - 1, depth), &l->ordering_word) ||
    !xfer.ring(true, &l->doorbell)) {
```

一次传输的过程是 `queue_udma.cpp` 第 16 到 72 行：

1. **写搬运请求**：在 UDMA 的 SQ 里写一条 64 字节的请求，写明读写方向、远端区域的地址、本地显存地址和长度。
2. **清理缓存**：把显存里被改动过的缓存行写回，保证 UDMA 读到的是新内容。
3. **敲 UDMA 的 SQ doorbell**：用 `st_dev` 指令直接写。
4. **轮询 UDMA 的 CQ**：最多读 100 万次，直到完成项出现。
5. **敲 UDMA 的 CQ doorbell**：告诉 UDMA 这条完成项已经取走。

因为每一步都等到上一步完成，所以不需要 fence。

写操作要先对这一批里的每个请求各做一次传输，把数据页写进数据槽，然后才写入命令（`queue_protocol.hpp` 第 38 到 45 行）。

### 4.6 完成阶段

完成阶段由 `udma_finish_kernel` 完成，主体是 `queue_protocol.hpp` 第 66 到 127 行的 `retire`。

1. **读回一段完成队列**：一次传输。
2. **检查副本**：核对每条记录的阶段位、命令编号和状态码。
3. **取回数据**：一次传输里写入多条搬运请求，每个成功的请求读一块，只有最后一条请求要求完成通知。AIV 只等待一次（`queue_udma.cpp` 第 79 到 98 行）。
4. **重复前三步**：还有请求没完成时再读一轮。读到的记录一直没就绪的次数达到上限时，链路被标记为故障。上限默认是 10 万次。
5. **敲 CQ doorbell**：一次传输。

所以一批读请求在完成阶段至少要 3 次传输。

### 4.7 缓存维护

AIV 写显存后，新内容可能还在 AIV 的缓存里，UDMA 引擎读显存时看不到。所以每次传输前后都要维护缓存（`queue_udma.cpp` 第 64 行和第 70 行）：

- **UDMA 要读显存之前**（写入主机或写入 doorbell）：先把缓存行写回显存。
- **UDMA 写完显存之后**（从主机读回）：再丢弃缓存里的旧内容。

一次读多块数据时，AIV 会清理和丢弃整个缓存（第 93 行和第 96 行），因为这些数据页可能分散在不同的显存区域。

### 4.8 NPU 路径的时序

```mermaid
sequenceDiagram
    autonumber
    participant App as 应用<br/>ACL stream
    participant AIV as AIV<br/>每条链路一个
    participant UQ as UDMA 的 SQ 和 CQ<br/>NPU 显存
    participant UDMA as UDMA 引擎
    participant Mem as 主机内存<br/>SQ、CQ、数据槽
    participant DB as SSD 的 doorbell 寄存器
    participant SSD as SSD 控制器

    App->>AIV: submit_batches
    rect rgb(225, 239, 255)
        Note over AIV,Mem: 提交阶段，三次传输依次进行
        AIV->>UQ: 写一条搬运请求
        AIV->>UDMA: 敲 UDMA 的 SQ doorbell
        UDMA->>Mem: 把一批 NVMe 命令写入 SQ
        UDMA->>UQ: 写一条完成项
        AIV->>UQ: 轮询到完成项，敲 UDMA 的 CQ doorbell
        AIV->>UDMA: 第二次传输，回读 SQ 的一个字
        UDMA->>UQ: 写一条完成项
        AIV->>UQ: 轮询到完成项
        AIV->>UDMA: 第三次传输，写 SQ doorbell
        UDMA->>DB: 写 4 字节
        UDMA->>UQ: 写一条完成项
        AIV->>UQ: 轮询到完成项
    end
    AIV-->>App: 返回

    DB->>SSD: 通知取命令
    SSD->>Mem: 读取命令，把数据 DMA 到数据槽，写入 CQ

    App->>AIV: finish_batches
    rect rgb(225, 255, 230)
        Note over AIV,Mem: 完成阶段，至少三次传输
        AIV->>UDMA: 读一段 CQ
        UDMA->>UQ: 写一条完成项
        AIV->>UQ: 轮询到完成项，检查 CQ 副本
        AIV->>UDMA: 多条搬运请求读数据页，只等一次完成
        UDMA->>UQ: 写一条完成项
        AIV->>UQ: 轮询到完成项
        AIV->>UDMA: 写 CQ doorbell
        UDMA->>DB: 写 4 字节
        UDMA->>UQ: 写一条完成项
        AIV->>UQ: 轮询到完成项
    end
    AIV-->>App: 每个请求的结果写入 IoStatus
```

### 4.9 doorbell 段的一个区别

GPU 路径里，doorbell 区域正好是 4 个字节。NPU 路径不同，`target/transport_urma.h` 第 76 到 83 行登记的是 doorbell 所在的整个 4 KiB 页：

```c
/* UMMU grants a complete page; expose only the logical 32-bit doorbell
 * addresses to the initiator. The page also contains adjacent doorbells. */
for(i=0;i<2;i++) {
    db=(void *)t->bar+NVME_REG_DBS+(2*t->ep.qid+i)*t->ep.db_stride;
    ret=urma_region(t,eid_index,MFLASHKV_URMA_SQDB+i,(void *)((uintptr_t)db&PAGE_MASK),
                    PAGE_SIZE,db,4,UBCORE_ACCESS_READ|UBCORE_ACCESS_WRITE);
```

原因是 UDMA 的内存管理单元以页为单位授权。目标模块只把 4 字节的逻辑地址告诉发起端，但这一页里还包含相邻队列的 doorbell。

---

## 5. GPU 方案与 NPU 方案的对比

| 项目 | GPU 方案 | NPU 方案 |
|---|---|---|
| 驱动队列的角色 | warp | AIV |
| 访问远端的途径 | 本地网卡发 RDMA | UDMA 引擎访问 URMA 段 |
| 使用的库和接口 | DOCA GPUNetIO | HCCP、URMA、ACLSHMEM |
| SSD 的位置 | 可以在另一台主机上，通过 RoCEv2 访问 | 必须和 NPU 在同一台主机上 |
| 队列深度 | 256、512、1024 或 2048，编译时选择，默认 2048 | 固定 256 |
| 提交阶段的做法 | 三个操作连成一串，交给网卡后立即返回 | 三次传输依次进行，每次都等完成 |
| 提交阶段的请求数 | 3 个 RDMA 请求，敲 1 次网卡的 doorbell | 3 次 UDMA 传输 |
| 保证命令先于 doorbell 到达 | 回读加 fence | 每次传输等到完成后再做下一步 |
| 读数据 | 每 16 块一个 RDMA READ | 一次传输带多条搬运请求 |
| 轮询的对象 | 本地网卡的完成队列 | UDMA 的完成队列 |
| 缓存维护 | 不需要 | 每次传输前后都要做 |
| 数据槽的位置 | 存储端主机内存，或存储端主机上一块 GPU 的显存 | 只能在主机内存 |
| 公开的性能数据 | 论文第 8 节 | 没有 |

两种方案的共同点：

- **目标模块相同**：同一个内核模块，编译时选择传输方式。
- **开放的 5 个区域相同**。
- **NVMe 命令相同**：两种加速器调用同一个 `fill_rw` 函数。
- **批次接口相同**：使用同一套 `IoRequest`、`IoBatch` 和 `IoStatus`。
- **提交阶段和完成阶段的三步、五步相同**：区别只在把操作交给谁去执行。

---

## 6. 效果

下面的数字来自论文，都是 GPU 路径的测量结果。

### 6.1 延迟

论文表 1，4 KiB 读取：

| 路径 | 块数 | 中位延迟（微秒） | P99（微秒） |
|---|---|---|---|
| 本地 SSD，fio，队列深度 1 | 1 | 32.3 | 37.1 |
| 远端，单个读取 | 1 | 65.6 | 82.4 |
| 远端，整批读取 | 64 | 137.0 | 155.7 |
| 远端，逐个完成 | 16 | 802.1 | 825.6 |

- **跨节点的代价**：单个读取的延迟从 32.3 微秒增加到 65.6 微秒。
- **批量读取的收益**：64 块整批读取用 137 微秒，平均每块 2.1 微秒。

### 6.2 提交和完成的耗时

论文 8.5 节，8 块远端 SSD 上读取 150 块：

| 项目 | 耗时（微秒） |
|---|---|
| 提交阶段 | 16.22 |
| 完成阶段，提交后立即调用 | 91.52 |
| 完成阶段，SSD 已经读完时调用 | 43.01 |

| 提交方式 | 提交耗时（微秒） | 提交和完成连着调用的总耗时（微秒） |
|---|---|---|
| 先等回读完成，再敲门铃 | 55.26 | 151.39 |
| 写命令、回读、敲门铃连成一串 | 16.22 | 110.11 |

---

## 7. 和 NVMe-oF 的区别

NVMe-oF 是把 NVMe 命令通过网络发送的标准协议。它和 MFlashKV 的直通都能让一台机器访问另一台机器的 SSD，区别在于存储端的 CPU 是否参与每个请求。

| 项目 | NVMe-oF | MFlashKV 直通 |
|---|---|---|
| 谁把命令放进 SSD 的队列 | 存储端的软件 | 加速器自己 |
| 存储端 CPU 的工作量 | 处理每一个请求 | 只做初始化 |
| 数据在存储端的位置 | 先进入存储端主机内存，再由软件交给 SSD | SSD 直接读写数据槽 |

---

## 8. 使用时的注意事项

这些事项来自 `README.md`。

- **SSD 必须离线**：加载目标模块前，要卸载文件系统、关闭交换空间，并解绑原来的驱动。模块运行期间，Linux 看不到这块 SSD 的块设备。
- **数据不会被清除**：接管控制器不会格式化或擦除数据。停止模块并重新绑定原来的驱动后，文件系统可以重新挂载。
- **写操作会覆盖数据**：写操作绕过文件系统，直接覆盖指定的 4 KiB 块。写错位置可能损坏文件系统，而且无法撤销。写操作只应在专门用于测试的 SSD 上运行。
- **端点文件包含访问密钥**：`target.bin`、`peer.bin` 和 URMA 端点文件里有访问密钥，应当保存在私有目录里，并通过受控的渠道传输。
- **NPU 的队列只能使用一次**：NPU 示例程序运行结束后，要停止并重新初始化目标模块，重新生成端点文件，才能再次使用这个队列。

---

## 9. 代码索引

| 文件 | 内容 |
|---|---|
| `target/mflashkv_target.c` | 目标模块：接管 SSD，创建队列，分配数据槽 |
| `target/transport_verbs.h` | GPU 路径的登记方式：RDMA 内存区域 |
| `target/transport_urma.h` | NPU 路径的登记方式：URMA 段 |
| `target/target_ctl.c` | 管理目标模块的命令行工具 |
| `include/mflashkv/target_uapi.h` | GPU 路径的端点信息格式 |
| `include/mflashkv/urma_uapi.h` | NPU 路径的端点信息格式 |
| `include/mflashkv/batch.hpp` | 两种路径共用的 `IoRequest`、`IoBatch`、`IoStatus` |
| `include/mflashkv/nvme.hpp` | NVMe 命令和完成记录的格式 |
| `src/cuda/host.cc` | GPU 一侧的建立连接和登记显存 |
| `src/cuda/rdma.cuh` | 在显存里写网卡的请求，敲网卡的 doorbell |
| `src/cuda/batch.cuh` | GPU 路径提交和完成的主体 |
| `src/cuda/batch_kernels.cu` | GPU 的 `issue` 和 `finish` 两个 kernel |
| `src/ascend/link.cc` | NPU 一侧的建立连接 |
| `src/ascend/queue_udma.cpp` | AIV 发起一次 UDMA 传输，以及两个 kernel |
| `src/ascend/queue_protocol.hpp` | NPU 路径提交和完成的主体 |
| `src/ascend/urma_host.cc` | 检查端点信息，准备链路 |
