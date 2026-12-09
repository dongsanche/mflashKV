# MFlashKV 与 GNoF 的 I/O 路径对比图

每个主题各有一张系统架构图和一张时序图，共十张。架构图按机器或部件分区，标出各个组件以及它们之间的交互；时序图表示这些交互的先后顺序。两张图里的编号各自独立，互不对应。图用 Mermaid 绘制，需要支持 Mermaid 的查看器（GitHub、VS Code 的 Mermaid 插件、Typora 等）。

- **时序图**：灰色底的部分只在建立连接时执行一次，之后不再参与 I/O。
- **架构图**：灰色组件只在建立连接时工作。虚线表示初始化，细箭头表示控制或命令，粗箭头表示数据流动。

---

## 1. MFlashKV 的 GPU 路径

- CPU 只在目标端做初始化，数据路径上没有任何 CPU 参与。
- GPU 上有两个 kernel：`issue` 负责提交，`finish` 负责完成。两者之间应用可以运行其他计算。
- SSD 可以在另一台机器上，通过 RoCEv2 访问。

### 1.1 系统架构图

```mermaid
flowchart LR
    subgraph SG1["服务节点，GPU 所在机器"]
        CCPU["客户端 CPU<br/>建立连接"]
        APP["应用计算 kernel"]
        ISSUE["issue kernel<br/>每条链路一个 warp"]
        FIN["finish kernel<br/>每条链路一个 warp"]
        HBM["GPU 显存<br/>命令暂存、数据页、IoStatus"]
        NIC["本地网卡<br/>DOCA GPUNetIO"]
    end
    NET(("RoCEv2 网络"))
    subgraph SG2["存储节点，SSD 所在机器"]
        TNIC["目标端网卡"]
        TCPU["目标端 CPU<br/>内核模块，只做初始化"]
        MEM["主机内存<br/>SQ、CQ、数据槽"]
        DB["SSD 的 doorbell 寄存器"]
        SSD["SSD 控制器<br/>DMA 引擎"]
    end

    classDef init fill:#eeeeee,stroke:#999999,color:#333333
    class CCPU,TCPU init

    CCPU -.->|"初始化，建立队列对"| NIC
    TCPU -.->|"初始化，创建队列并注册内存区域"| MEM

    APP -->|"1 submit_batches"| ISSUE
    ISSUE -->|"2 写好一串 WQE，敲一次网卡 doorbell"| NIC
    NIC -->|"3 RDMA WRITE，命令写入 SQ"| TNIC
    TNIC -->|"4 PCIe 写入"| MEM
    NIC -->|"5 RDMA READ，回读 SQ"| TNIC
    NIC -->|"6 带 fence 的 RDMA WRITE，敲 SQ doorbell"| TNIC
    TNIC -->|"7 PCIe 写 doorbell"| DB
    DB -->|"8 通知取命令"| SSD
    SSD -->|"9 读取 SQ 中的命令"| MEM
    SSD ==>|"10 数据 DMA 到数据槽，并写 CQ"| MEM
    APP -->|"11 finish_batches"| FIN
    FIN -->|"12 写好一串 WQE，敲一次网卡 doorbell"| NIC
    NIC -->|"13 RDMA READ，读回 CQ 和数据页"| TNIC
    TNIC ==>|"14 数据进入 GPU 显存"| HBM
    NIC -->|"15 RDMA WRITE，敲 CQ doorbell"| TNIC
    FIN -->|"16 写入每个请求的 IoStatus"| HBM
    HBM -->|"17 应用读取结果"| APP
```

架构图中的编号表示一次读取的先后顺序。第 3 到 7 步由本地网卡依次执行，GPU 不参与等待；第 10 步由 SSD 独立完成。

### 1.2 时序图

```mermaid
sequenceDiagram
    autonumber
    participant App as 应用计算 kernel<br/>GPU 显存
    participant Issue as issue kernel<br/>每条链路一个 warp
    participant NIC as 本地网卡<br/>DOCA GPUNetIO
    participant Mem as SSD 主机内存<br/>SQ、CQ、数据槽
    participant SSD as SSD 控制器<br/>doorbell 寄存器
    participant TCPU as 目标端 CPU<br/>内核模块

    rect rgb(235, 235, 235)
    Note over TCPU: 初始化，之后退出 I/O 路径
    TCPU->>Mem: 独占 SSD，创建 NVMe 队列和数据槽
    TCPU->>Mem: 把 5 个区域注册为 RDMA 内存区域
    Note over NIC,TCPU: 两端交换端点文件后建立 RC 队列对
    end

    App->>Issue: submit_batches

    rect rgb(225, 239, 255)
    Note over Issue,SSD: 提交阶段，一串 WQE 只敲一次网卡 doorbell
    Issue->>Mem: RDMA WRITE 一批 NVMe 命令到 SQ
    Issue->>Mem: RDMA READ 回读 SQ 的一个字，保证顺序
    Issue->>SSD: 带 fence 的 RDMA WRITE 敲 SQ doorbell
    Issue-->>App: 立即返回，读取在后台进行
    end

    SSD->>Mem: 取命令，把数据 DMA 到数据槽，写 CQ
    Note over SSD,Mem: SSD 独立处理，没有 CPU 参与

    Note over App: 应用在这里运行其他计算

    App->>Issue: finish_batches

    rect rgb(225, 255, 230)
    Note over Issue,SSD: 完成阶段
    Issue->>Mem: RDMA READ 读回 CQ
    Issue->>Mem: RDMA READ 把数据页读进 GPU 显存
    Issue->>SSD: RDMA WRITE 敲 CQ doorbell
    Issue-->>App: 每个请求的状态写入 IoStatus
    end
```

读数据有两种策略：`Fused` 把读 CQ 和读数据页放在同一串请求里；`Pipelined` 先读 CQ，再只读成功请求的数据页。

---

## 2. MFlashKV 的 NPU 路径

- 目标端内核模块和 GPU 路径是同一个，只是改为把队列注册成 URMA 段。
- SSD、CPU 和 NPU 必须在同一台机器上，NPU 用自己的 UDMA 引擎访问主机内存。
- 每次传输都要等 UDMA 完成后才进行下一步，提交阶段是串行的。

### 2.1 系统架构图

```mermaid
flowchart LR
    subgraph SG1["NPU"]
        APP["应用<br/>ACL stream"]
        SUB["提交 kernel<br/>每条链路一个 AIV"]
        FIN["完成 kernel<br/>每条链路一个 AIV"]
        HBM["NPU 显存<br/>命令暂存、数据页、IoStatus"]
        UDMA["UDMA 引擎"]
    end
    subgraph SG2["主机，与 NPU 在同一台机器"]
        CPU["主机 CPU<br/>open_link，只做初始化"]
        URMA["CPU 侧的 URMA 端点<br/>导出 SQ、CQ、doorbell、数据槽"]
        MEM["主机内存<br/>SQ、CQ、数据槽"]
        DB["SSD 的 doorbell 寄存器"]
        SSD["SSD 控制器<br/>DMA 引擎"]
    end

    classDef init fill:#eeeeee,stroke:#999999,color:#333333
    class CPU init

    CPU -.->|"初始化"| URMA
    CPU -.->|"初始化，创建 UDMA 队列并导入端点"| UDMA

    APP -->|"1 submit_batches"| SUB
    SUB -->|"2 写请求，把命令写到 SQ，等待完成"| UDMA
    SUB -->|"3 写请求，回读 SQ，等待完成"| UDMA
    SUB -->|"4 写请求，敲 SQ doorbell，等待完成"| UDMA
    UDMA -->|"命令写入 SQ"| MEM
    UDMA -->|"写 doorbell"| DB
    DB -->|"5 通知取命令"| SSD
    SSD -->|"6 读取 SQ 中的命令"| MEM
    SSD ==>|"7 数据 DMA 到数据槽，并写 CQ"| MEM
    APP -->|"8 finish_batches"| FIN
    FIN -->|"9 读 CQ，未就绪就重读"| UDMA
    FIN -->|"10 读成功请求的数据页，整组等待一次"| UDMA
    UDMA ==>|"数据进入 NPU 显存"| HBM
    FIN -->|"11 敲 CQ doorbell，等待完成"| UDMA
    FIN -->|"12 写入每个请求的 IoStatus"| HBM
    HBM -->|"13 应用读取结果"| APP
```

### 2.2 时序图

```mermaid
sequenceDiagram
    autonumber
    participant App as 应用<br/>ACL stream
    participant Sub as 提交 kernel<br/>每条链路一个 AIV
    participant Fin as 完成 kernel<br/>每条链路一个 AIV
    participant UDMA as NPU 的 UDMA 引擎
    participant Mem as 主机内存<br/>SQ、CQ、数据槽
    participant SSD as SSD 控制器<br/>doorbell 寄存器
    participant CPU as 主机 CPU

    rect rgb(235, 235, 235)
    Note over CPU: 初始化，之后退出 I/O 路径
    CPU->>Mem: 独占 SSD，创建 NVMe 队列和数据槽
    CPU->>Mem: 把 5 个区域注册为 URMA 段
    CPU->>UDMA: open_link 创建 UDMA 队列并导入 CPU 侧端点
    end

    App->>Sub: submit_batches

    rect rgb(225, 239, 255)
    Note over Sub,UDMA: 提交阶段，三步各自等待完成
    Sub->>UDMA: 写请求，把一批 NVMe 命令写到 SQ
    UDMA-->>Sub: 轮询完成项
    Sub->>UDMA: 回读 SQ 的一个字，保证顺序
    UDMA-->>Sub: 轮询完成项
    Sub->>UDMA: 写 SQ doorbell
    UDMA-->>Sub: 轮询完成项
    end

    SSD->>Mem: 取命令，把数据 DMA 到数据槽，写 CQ

    App->>Fin: finish_batches

    rect rgb(225, 255, 230)
    Note over Fin,UDMA: 完成阶段
    loop 读到的完成项未就绪时重读，最多 max_polls 次
        Fin->>UDMA: 读回一段 CQ
        UDMA-->>Fin: 轮询完成项
    end
    Fin->>UDMA: 发多个请求读数据页，只有最后一个请求完成通知
    UDMA-->>Fin: 整组只轮询一次
    Fin->>UDMA: 写 CQ doorbell
    UDMA-->>Fin: 轮询完成项
    Fin-->>App: 每个请求的状态写入 IoStatus
    end
```

写操作时，提交阶段还要先把每个数据页各用一次传输写到数据槽，每一页都单独等待完成。

---

## 3. GNoF

- CPU 只负责建立连接、管理队列和保活线程。
- GPU 线程自己构造标准 NVMe-oF 命令，目标端是不加修改的 SPDK。
- 数据由目标端单边 RDMA 直接写进 GPU 显存，不经过客户端主机内存。
- 目标端的 CPU 仍然要处理每一个请求。

### 3.1 系统架构图

```mermaid
flowchart LR
    subgraph SG1["GPU 客户端节点"]
        CPU["客户端主机 CPU<br/>控制面，加一个保活线程"]
        APP["应用线程"]
        PC["GPU 页缓存<br/>gnof_pc"]
        ENG["设备 I/O 引擎<br/>GPU 线程"]
        HBM["GPU 显存<br/>已注册的缓冲池"]
        NIC["本地 mlx5 网卡<br/>SQ、CQ、doorbell 映射给 GPU"]
    end
    NET(("RDMA 网络"))
    subgraph SG2["存储目标节点"]
        TNIC["目标端网卡"]
        SPDK["SPDK NVMe-oF 目标<br/>目标端 CPU 处理每个请求"]
        SSD["SSD"]
    end

    classDef init fill:#eeeeee,stroke:#999999,color:#333333
    class CPU init

    CPU -.->|"初始化，建立连接并注册显存"| NIC
    CPU -.->|"初始化，建立管理队列"| SPDK

    APP -->|"1 gnof_pc_fetch"| PC
    PC -->|"2 缓存未命中，提交读取"| ENG
    ENG -->|"3 写命令胶囊和 WQE，每批敲一次 doorbell"| NIC
    NIC -->|"4 RDMA SEND，命令胶囊"| TNIC
    TNIC -->|"5 转交命令"| SPDK
    SPDK -->|"6 NVMe 命令"| SSD
    SSD ==>|"7 数据就绪"| SPDK
    SPDK -->|"8 单边 RDMA WRITE"| TNIC
    TNIC ==>|"数据直接进入 GPU 显存"| HBM
    SPDK -->|"9 RDMA SEND，16 字节响应胶囊"| TNIC
    TNIC -->|"响应进入网卡的 CQ"| NIC
    NIC -->|"10 完成项可读"| ENG
    ENG -->|"11 无锁查看，加锁后批量回收，更新槽位计数器"| APP
    APP -->|"12 gnof_wait"| ENG
    PC -->|"缓存命中时直接返回"| APP
```

架构图中的第 5 到 9 步都由目标端 CPU 参与。

### 3.2 时序图

```mermaid
sequenceDiagram
    autonumber
    participant T as 应用线程<br/>GPU
    participant PC as GPU 页缓存<br/>gnof_pc
    participant ENG as 设备 I/O 引擎<br/>GPU 线程
    participant NIC as 本地 mlx5 网卡<br/>队列映射给 GPU
    participant SPDK as SPDK 目标<br/>目标端 CPU
    participant SSD as SSD
    participant CPU as 客户端主机 CPU

    rect rgb(235, 235, 235)
    Note over CPU: 控制面，之后退出 I/O 路径
    CPU->>NIC: 建立连接，注册显存，映射网卡队列
    CPU->>SPDK: 建立管理队列
    Note over CPU: 留一个保活线程
    end

    T->>PC: gnof_pc_fetch

    alt 页缓存命中
        PC-->>T: READY，直接使用
    else 页缓存缺失
        PC->>ENG: gnof_submit_read
        ENG->>NIC: 申请槽位，写 64 字节命令胶囊和 WQE
        Note over ENG: 多个线程的请求由 doorbell mover 合并
        ENG->>NIC: 每批只敲一次 doorbell
        NIC->>SPDK: RDMA SEND 命令胶囊
        SPDK->>SSD: 提交 NVMe 命令
        SSD-->>SPDK: 数据就绪
        SPDK->>T: 单边 RDMA WRITE 把数据写入 GPU 显存
        SPDK->>NIC: SEND 16 字节响应胶囊
        PC-->>T: PENDING
    end

    T->>ENG: gnof_wait

    rect rgb(225, 255, 230)
    Note over ENG,NIC: 批量回收完成
    loop 直到该槽位的完成计数器超过目标值
        ENG->>NIC: 无锁查看 CQ 队首
        NIC-->>ENG: 有完成项时加锁，一次处理全部，计数器加 1
    end
    ENG-->>T: 完成
    end
```

GNoF 的等待线程在阻塞时会顺手帮忙处理 CQ，所以等待的线程越多，回收完成的线程也越多。

---

## 4. 三者的区别

| | MFlashKV GPU 路径 | MFlashKV NPU 路径 | GNoF |
|---|---|---|---|
| 谁发起 I/O | GPU 的 warp | NPU 的 AIV | GPU 线程 |
| 网络传输 | 网卡做 RDMA | NPU 的 UDMA 引擎 | 网卡做 RDMA |
| 命令格式 | 直接写 NVMe 命令到远端 SQ | 直接写 NVMe 命令到主机 SQ | 标准 NVMe-oF 命令胶囊 |
| 提交阶段 | 一串 WQE，只敲一次 doorbell | 三次传输，每次都等完成 | 每批只敲一次 doorbell |
| 数据如何到达加速器 | SSD 写入目标机数据槽，GPU 再用 RDMA READ 读走 | SSD 写入主机数据槽，NPU 再用 UDMA 读走 | 目标端单边 RDMA 直接写入 GPU 显存 |
| 完成通知 | GPU 主动读 NVMe 的 CQ | AIV 主动读 NVMe 的 CQ | 目标端发来响应胶囊，GPU 读网卡的 CQ |
| 等待方式 | `finish` kernel 轮询到本批结束 | 几乎每次传输都轮询到完成 | 无锁查看，批量回收，计数器只增不减 |
| 客户端 CPU | 建立连接 | 建立连接 | 建立连接，加一个保活线程 |
| 目标端 CPU | 不在 I/O 路径上 | 不在 I/O 路径上 | 处理每一个请求 |
| 目标端软件 | 专有内核模块，独占 SSD | 同左 | 不加修改的 SPDK |
| SSD 位置 | 可以在另一台机器 | 必须和 NPU 同机 | 在另一台机器 |
| 队列深度 | 256 到 2048 | 固定 256 | 每个通道 256 |
| 块大小 | 固定 4 KiB | 固定 4 KiB | 4 KiB，上面还有一层页缓存 |
| 代码 | MIT 开源 | MIT 开源 | 未公开 |

### 主要差别

- **改进的位置不同**：MFlashKV 改的是目标端，用专有模块替掉 CPU，让加速器直接操作 NVMe 队列。GNoF 改的是客户端的提交和完成方式，目标端沿用标准 NVMe-oF。
- **数据跳数不同**：MFlashKV 的数据先落到目标机的内存，再由加速器搬走；GNoF 的数据由目标端直接写进 GPU 显存，少一次中转。
- **部署代价不同**：GNoF 接任何 SPDK 目标都能用。MFlashKV 要求特定厂商的 SSD，并且加载模块后 Linux 不能再使用这块盘。
- **轮询开销的处理不同**：GNoF 用合并 doorbell 和批量回收把 GPU 占用降到约 1%。MFlashKV 的 GPU 路径靠拆分提交和完成、按批处理来减少占用；NPU 路径的每次传输都要等待，开销主要取决于同机访问的低延迟。

---

## 5. GPU 提交阶段各组件的交互

GPU 提交一批命令时经过的组件如下：

| 组件 | 在提交阶段的职责 |
|---|---|
| GPU 上的 warp | 写好三个 WQE，敲一次网卡的 doorbell，然后返回 |
| 本地网卡（发送端） | 按 WQE 的要求发出 RDMA 请求，并执行 fence |
| 目标端网卡（响应端） | 按顺序处理请求，对目标机做 PCIe 读写 |
| 目标机内存里的 SQ | 存放 NVMe 命令，由 SSD 自己来取 |
| SSD 的 doorbell 寄存器 | 一旦被写入，SSD 就去 SQ 取命令 |
| SSD 的 DMA 引擎 | 读取 SQ 中的命令 |

### 5.1 直接写 doorbell 的问题

只有两笔 RDMA WRITE 时，目标端网卡按顺序处理它们，但两笔数据离开网卡后走的路径不同。下面两张图表示可能出问题的情况。

#### 系统架构图

```mermaid
flowchart TB
    NIC["本地网卡<br/>发送端"]
    TNIC["目标端网卡<br/>响应端"]
    MEM["目标机内存<br/>SQ"]
    DB["SSD 的 doorbell 寄存器"]
    DMA["SSD 的 DMA 引擎"]

    NIC -->|"1 RDMA WRITE，命令"| TNIC
    NIC -->|"2 RDMA WRITE，doorbell"| TNIC
    TNIC -->|"3 PCIe 写入命令数据"| MEM
    TNIC -->|"4 PCIe 写 doorbell"| DB
    DB -->|"5 通知取命令"| DMA
    DMA -->|"6 读取 SQ"| MEM
    MEM -.->|"可能读到还没更新的内容"| DMA
```

图中第 3 步和第 4 步离开目标端网卡后不再有顺序保证。

#### 时序图

```mermaid
sequenceDiagram
    participant GPU as GPU warp
    participant NIC as 本地网卡<br/>发送端
    participant TNIC as 目标端网卡<br/>响应端
    participant MEM as 目标机内存<br/>SQ
    participant SSD as SSD 控制器<br/>doorbell 寄存器
    participant DMA as SSD 的 DMA 引擎

    GPU->>NIC: WQE 1，写命令到 SQ
    GPU->>NIC: WQE 2，写 doorbell
    GPU->>NIC: 敲一次网卡 doorbell

    NIC->>TNIC: RDMA WRITE，命令
    TNIC->>MEM: PCIe 写入命令数据
    NIC->>TNIC: RDMA WRITE，doorbell
    TNIC->>SSD: PCIe 写 doorbell

    Note over MEM,DMA: 两笔写入走不同路径，生效的先后没有保证
    SSD->>DMA: doorbell 生效，去取命令
    DMA->>MEM: 读取 SQ
    MEM-->>DMA: 可能读到还没更新的内容
    Note over DMA: SSD 执行到错误或旧的命令
```

如果只给 doorbell 那个 WQE 加 fence 而不插入回读，时序和上面完全一样。fence 只让网卡等待前面的 RDMA READ，这里没有 READ，所以它不起作用。

### 5.2 实际的做法：回读加 fence

#### 系统架构图

```mermaid
flowchart TB
    NIC["本地网卡<br/>发送端"]
    TNIC["目标端网卡<br/>响应端"]
    MEM["目标机内存<br/>SQ"]
    DB["SSD 的 doorbell 寄存器"]
    DMA["SSD 的 DMA 引擎"]

    NIC -->|"1 RDMA WRITE，命令"| TNIC
    TNIC -->|"2 PCIe 写入命令数据"| MEM
    NIC -->|"3 RDMA READ，回读同一地址"| TNIC
    TNIC -->|"4 PCIe 读"| MEM
    MEM -.->|"5 返回新数据"| TNIC
    TNIC -.->|"6 READ 响应"| NIC
    NIC -->|"7 带 fence 的 RDMA WRITE，doorbell"| TNIC
    TNIC -->|"8 PCIe 写 doorbell"| DB
    DB -->|"9 通知取命令"| DMA
    DMA -->|"10 读取 SQ"| MEM
    MEM ==>|"读到完整的命令"| DMA
```

图中第 7 步一定发生在第 6 步之后，因为 doorbell 那个 WQE 带 fence。

#### 时序图

```mermaid
sequenceDiagram
    participant GPU as GPU warp
    participant NIC as 本地网卡<br/>发送端
    participant TNIC as 目标端网卡<br/>响应端
    participant MEM as 目标机内存<br/>SQ
    participant SSD as SSD 控制器<br/>doorbell 寄存器
    participant DMA as SSD 的 DMA 引擎

    GPU->>NIC: WQE 1，写命令到 SQ
    GPU->>NIC: WQE 2，回读 SQ 中刚写的位置
    GPU->>NIC: WQE 3，写 doorbell，带 fence
    GPU->>NIC: 敲一次网卡 doorbell

    rect rgb(225, 239, 255)
    Note over NIC,MEM: 第一步，RC 本身保证 WRITE 先于 READ
    NIC->>TNIC: RDMA WRITE，命令
    TNIC->>MEM: PCIe 写入命令数据
    NIC->>TNIC: RDMA READ，回读
    TNIC->>MEM: PCIe 读同一个地址
    MEM-->>TNIC: 返回新数据
    TNIC-->>NIC: READ 响应
    end

    rect rgb(255, 240, 220)
    Note over NIC: 第二步，fence 起作用<br/>收到 READ 响应后才发出 doorbell
    NIC->>TNIC: RDMA WRITE，doorbell
    TNIC->>SSD: PCIe 写 doorbell
    end

    SSD->>DMA: doorbell 生效，去取命令
    DMA->>MEM: 读取 SQ
    MEM-->>DMA: 读到完整的命令
```

两个机制各管一步：

- **回读**：READ 排在命令写入之后，目标端网卡必须先处理完写入再处理 READ。它的响应回到本地网卡，说明命令数据已经写入目标机。
- **fence**：doorbell 的 WRITE 排在 READ 之后。发送端网卡本来可以把它提前到 READ 之前发出，fence 禁止了这种调换。

### 5.3 相邻请求的顺序保证

| 相邻的一对 | 发送端 | 目标端网卡 | 需要的处理 |
|---|---|---|---|
| WRITE 之后 READ | 不会调换 | 按顺序处理，READ 能读到新数据 | 不需要 |
| READ 之后 WRITE | 没有 fence 时可以调换 | 按顺序处理 | WRITE 带 fence |
| WRITE 之后 WRITE | 不会调换 | 按顺序处理 | 不需要，但不保证第三方看到的顺序 |

这些保证描述的都是目标端网卡的视角。SSD 能否取到已经写入的命令，取决于平台 PCIe 的排序行为。

### 5.4 为什么连续两个 WRITE 不够

同一条 RC 队列上连续两个 WRITE 是保序的：目标端网卡先处理命令写入，再处理 doorbell 写入。对普通的内存写入来说这就够了，因为第一笔数据已经写进内存，之后任何读取都能得到新数据。

MFlashKV 的情况不同。doorbell 写入的不是内存，而是 SSD 的一个寄存器，它写入之后会触发另一个设备去读内存，也就是 SSD 的 DMA 引擎去取命令。这里需要保证先后的是下面两件事：

- SSD 能读到内存里的命令数据。
- SSD 看到 doorbell 被写入。

RC 的顺序保证只约束目标端网卡的处理顺序，没有覆盖第一件事。命令数据从网卡到内存、doorbell 从网卡到 SSD、SSD 的取命令请求从 SSD 到内存，走的是三条不同的路径，RDMA 规范没有对这三条路径之间的先后做出承诺。

在很多机器上，连续两个 WRITE 很可能不会出问题，因为网卡按顺序发出 PCIe 写入，命令数据通常会先到内存。但这取决于 PCIe 拓扑：两笔写入可能停在路径上不同位置的缓冲区里，而 SSD 的读取请求走的是另一条路。RDMA 规范和 PCIe 规范都没有对这种跨路径的先后给出保证。

回读的作用是把这种依赖平台的隐式顺序，换成有一次明确确认的顺序。读响应回来，说明命令数据已经写到了可被读回的位置，doorbell 在这之后才发出。它比连续两个 WRITE 更可靠，但 SSD 最终能否取到数据，仍然取决于平台的 PCIe 行为。
