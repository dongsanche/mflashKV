# MFlashKV 与 GNoF 的 I/O 路径对比图

第 2 到 4 节各有一张系统架构图和一张时序图，第 6 节展开 GPU 的提交阶段，第 7 节展开 NPU 路径上 AIV、UDMA 和 SSD 的交互。架构图按机器或部件分区，标出各个组件以及它们之间的交互；时序图表示这些交互的先后顺序。两张图里的编号各自独立，互不对应。图用 Mermaid 绘制，需要支持 Mermaid 的查看器（GitHub、VS Code 的 Mermaid 插件、Typora 等）。

- **时序图**：灰色底的部分只在建立连接时执行一次，之后不再参与 I/O。
- **架构图**：灰色组件只在建立连接时工作。虚线表示初始化，细箭头表示控制或命令，粗箭头表示数据流动。

---

## 1. MFlashKV 的背景、目标和挑战

这一节的内容来自论文（`docs/MflashKV-MiniMax.pdf`）和仓库的 README。MFlashKV 有两层含义，论文讲的是整个系统，开源出来的只是其中的 I/O 引擎。

### 1.1 MFlashKV 是什么

- **论文里的 MFlashKV**：MiniMax 的一个模型与存储协同设计方案，让稀疏注意力直接在“HBM 加 SSD”两层存储上运行，KV 不再放在主机内存里。它用在 3T 参数规模的生产模型 MiniMax-M4 上。
- **开源仓库里的 MFlashKV**：上面的 I/O 引擎，让 GPU 或 NPU 直接对 NVMe SSD 读写 4 KiB 的块，两端的数据路径上都不需要 CPU 参与。
- **仓库包含的部分**：GPU 路径（CUDA 加 DOCA GPUNetIO）、NPU 路径（昇腾 950 的 AIV 加 UDMA）、SSD 一端的内核模块。论文里的模型改动和缓存规划器不在仓库里。

### 1.2 背景

- **智能体的多轮任务让 KV 不断累积**：智能体反复推理和调用工具，一个会话能积累几十万个 token。
- **稀疏注意力省了计算，但省不了存储**：每一步只读一部分 KV 块，但读哪些块每一步都在变，所以整份 KV 历史都要留着。
- **HBM 放不下**：万亿参数模型的权重已经占掉大部分 HBM。
- **主机内存也放不下，而且贵**：
  - DRAM 的单价大约是 SSD 的 22 倍，每 GB 10 到 34 美元，SSD 是 1.25 美元。
  - 一个节点最多 4 TB 内存。
  - 一个两节点的服务单元要容纳 1700 到 4000 个暂停中的会话，需要 9.4 到 21.9 TB。
- **现有做法**：HiSparse 和 ECHO 把完整 KV 留在主机内存，SolidAttention 和 Janus 把 KV 放在单个节点本地的 SSD 上。
- **生产环境的要求**：SSD 必须做成跨节点的独立资源池。原因是多轮会话要在任意节点上恢复，prefill 和 decode 分开部署，以及全局的前缀去重。

### 1.3 目的

把完整的 KV 放在跨节点的 SSD 池上，不占用主机内存，同时做到：

- 吞吐接近 KV 全放在 HBM 时的水平。
- 模型精度不明显下降。
- 存储容量可以扩展到 PB 级。

### 1.4 要解决的问题

把 KV 从本地 SSD 挪到跨节点 SSD 池之后，原有做法遇到三个问题。

#### 问题一：读 SSD 更慢，占用的处理器更多

- **延迟翻倍**：一次 4 KiB 读取的中位延迟，本地 SSD 是 32.3 微秒，跨节点是 65.6 微秒。
- **用 CPU 发请求代价高**：一块 SSD 用 fio 做 4 KiB 随机读，每秒 670 万次。任务数加倍后，CPU 占用从 27.8 核升到 42.4 核，吞吐不再增加。
- **用 GPU 发请求也有开销**：BaM 这类做法让 GPU 线程发出请求后一直空转等待，等待期间占用 GPU 的计算资源。
- **读的是大量小块随机数据**：
  - 一个 KV 条目只有 256 字节，却要读整个 4 KiB 页，浪费 93.8% 的带宽。
  - 逐个读 16 个块要 802 微秒，和一层 decode 的 812 微秒差不多长。
  - 一批里有任何一个块晚到，注意力都要等。

#### 问题二：选块的索引器成了新的瓶颈

- **计算量随历史长度增长**：注意力本身只读固定的 k 个块，但索引器要给全部历史打分。上下文 100 万 token 时，索引器占每层 decode 时间的比例从批次大小 2 时的 16%，升到批次大小 128 时的 63%。
- **索引占 HBM**：KV 移到 SSD 后，索引键反而占到每个请求 HBM 空间的 53% 到 95%。
- **重复扫描**：Janus 要跑两遍索引器，一遍预测要读的块，一遍确定最终结果。

#### 问题三：提前知道要读哪些块，会牺牲精度

- **提前预测不准**：不重新训练、直接用更早一层的隐状态来选块，会漏掉 12% 到 18% 该读的块，最差的层漏掉约一半。
- **不纠正就掉精度**：直接用预测结果，多键检索的准确率从 81.8% 降到 70% 左右。
- **纠正就要等**：Janus 的做法是补读漏掉的块，这些补读落在关键路径上，预取的效果被抵消。

论文认为这三个问题的根源相同：现有做法把模型当成黑盒，存储系统只能在模型外部想办法。

### 1.5 挑战与应对

| 挑战 | MFlashKV 的做法 |
|---|---|
| 什么时候才知道要读哪些块 | 改模型。训练索引器，让它用提前两层的隐状态直接给出最终要读的块。这样选块和取数有大约 1.5 层的计算时间可以重叠，也不需要补读 |
| 选块本身太慢、太占 HBM | 用和模型一起训练的 Softmax Pool 把索引压缩到四分之一，并存成 FP4。索引全部留在 HBM，扫描在前面一层的 MoE 计算时间内完成 |
| 每次读的块太小 | KV 用 16 个 token 共享的 FP8 表示，正好占一个 4 KiB 页，缺一个块只读一次 |
| 要读的块太多 | 每个 GPU 用一个所有层和请求共享的 HBM 缓存池，并在 prefill 阶段提前把 decode 要用的块放进去 |
| 发请求和等完成占用 CPU 或 GPU | 由 GPU 直接写 NVMe 队列并敲 doorbell。提交和完成拆成两个 kernel，中间不让任何处理器空转等待 |

最后一项就是开源出来的 I/O 引擎，第 6 节和第 7 节的图讲的就是这一部分。

### 1.6 效果

- 和 Janus 相比，输出吞吐是它的 1.5 到 1.8 倍，每个输出 token 的延迟降低 48% 到 52%。
- 和把 KV 放在主机内存的 HiSparse 相比，峰值吞吐高 25.3%。
- 模型经过继续训练后，在评测的任务上精度和原模型相当。

---

## 2. MFlashKV 的 GPU 路径

- CPU 只在目标端做初始化，数据路径上没有任何 CPU 参与。
- GPU 上有两个 kernel：`issue` 负责提交，`finish` 负责完成。两者之间应用可以运行其他计算。
- SSD 可以在另一台机器上，通过 RoCEv2 访问。

### 2.1 系统架构图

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

### 2.2 时序图

```mermaid
sequenceDiagram
    autonumber
    participant App as 应用计算 kernel<br/>GPU 显存
    participant Issue as issue kernel<br/>每条链路一个 warp
    participant Fin as finish kernel<br/>每条链路一个 warp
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

    App->>Fin: finish_batches

    rect rgb(225, 255, 230)
    Note over Fin,SSD: 完成阶段
    Fin->>Mem: RDMA READ 读回 CQ
    Fin->>Mem: RDMA READ 把数据页读进 GPU 显存
    Fin->>SSD: RDMA WRITE 敲 CQ doorbell
    Fin-->>App: 每个请求的状态写入 IoStatus
    end
```

读数据有两种策略：`Fused` 把读 CQ 和读数据页放在同一串请求里；`Pipelined` 先读 CQ，再只读成功请求的数据页。

---

## 3. MFlashKV 的 NPU 路径

- 目标端内核模块和 GPU 路径是同一个，只是改为把队列注册成 URMA 段。
- SSD、CPU 和 NPU 必须在同一台机器上，NPU 用自己的 UDMA 引擎访问主机内存。
- 每次传输都要等 UDMA 完成后才进行下一步，提交阶段是串行的。
- AIV 直接轮询的只有 UDMA 自己的 CQ。NVMe 的 CQ 在主机内存里，由 UDMA 拷进 NPU 显存后再检查，详见第 7 节。

### 3.1 系统架构图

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

### 3.2 时序图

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

## 4. GNoF

- CPU 只负责建立连接、管理队列和保活线程。
- GPU 线程自己构造标准 NVMe-oF 命令，目标端是不加修改的 SPDK。
- 数据由目标端单边 RDMA 直接写进 GPU 显存，不经过客户端主机内存。
- 目标端的 CPU 仍然要处理每一个请求。

### 4.1 系统架构图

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

### 4.2 时序图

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

## 5. 三者的区别

| | MFlashKV GPU 路径 | MFlashKV NPU 路径 | GNoF |
|---|---|---|---|
| 谁发起 I/O | GPU 的 warp | NPU 的 AIV | GPU 线程 |
| 网络传输 | 网卡做 RDMA | NPU 的 UDMA 引擎 | 网卡做 RDMA |
| 命令格式 | 直接写 NVMe 命令到远端 SQ | 直接写 NVMe 命令到主机 SQ | 标准 NVMe-oF 命令胶囊 |
| 提交阶段 | 一串 WQE，只敲一次 doorbell | 三次传输，每次都等完成 | 每批只敲一次 doorbell |
| 数据如何到达加速器 | SSD 写入目标机数据槽，GPU 再用 RDMA READ 读走 | SSD 写入主机数据槽，UDMA 再把数据读进 NPU 显存 | 目标端用单边 RDMA WRITE 写入 GPU 显存 |
| 直接轮询的 CQ | 本地网卡的 CQ | UDMA 引擎的 CQ | 本地网卡的 CQ |
| 完成通知 | GPU 用 RDMA READ 把 NVMe 的 CQ 读进显存，再检查副本 | UDMA 把 NVMe 的 CQ 拷进 NPU 显存，AIV 再检查副本 | 目标端发来响应胶囊，GPU 读网卡的 CQ |
| CQ doorbell | 用 RDMA WRITE 敲 SSD 的 CQ doorbell | AIV 让 UDMA 敲 SSD 的 CQ doorbell，自己直接敲 UDMA 的 CQ doorbell | 论文没有专门说明 |
| 等待方式 | `finish` kernel 轮询到本批结束 | 每一步都轮询 UDMA 的 CQ，只有读数据页是整组等一次 | 无锁查看，批量回收，计数器只增不减 |
| 客户端 CPU | 建立连接 | 建立连接 | 建立连接，加一个保活线程 |
| 目标端 CPU | 不在 I/O 路径上 | 不在 I/O 路径上 | 处理每一个请求 |
| 目标端软件 | 专有内核模块，独占 SSD | 同左 | 不加修改的 SPDK |
| SSD 位置 | 可以在另一台机器 | 必须和 NPU 同机 | 在另一台机器 |
| 队列深度 | 256 到 2048 | 固定 256 | 每个通道 256 |
| 块大小 | 固定 4 KiB | 固定 4 KiB | 4 KiB，上面还有一层页缓存 |
| 代码 | MIT 开源 | MIT 开源 | 未公开 |

### 主要差别

- **改进的位置不同**：MFlashKV 改的是目标端，用专有模块替掉 CPU，让加速器直接操作 NVMe 队列。GNoF 改的是客户端的提交和完成方式，目标端沿用标准 NVMe-oF。
- **数据搬运的方向不同**：两者读数据时都要经过目标机的内存。MFlashKV 由 GPU 用 RDMA READ 把数据从数据槽拉回显存；GNoF 的目标端是 SPDK，由它用 RDMA WRITE 把数据推进 GPU 显存。两者都不经过客户端的主机内存。
- **部署代价不同**：GNoF 接任何 SPDK 目标都能用。MFlashKV 要求特定厂商的 SSD，并且加载模块后 Linux 不能再使用这块盘。
- **轮询开销的处理不同**：GNoF 用合并 doorbell 和批量回收把 GPU 占用降到约 1%。MFlashKV 的 GPU 路径靠拆分提交和完成、按批处理来减少占用；NPU 路径的每次传输都要等待，开销主要取决于同机访问的低延迟。

---

## 6. GPU 提交阶段各组件的交互

GPU 提交一批命令时经过的组件如下：

| 组件 | 在提交阶段的职责 |
|---|---|
| GPU 上的 warp | 写好三个 WQE，敲一次网卡的 doorbell，然后返回 |
| 本地网卡（发送端） | 按 WQE 的要求发出 RDMA 请求，并执行 fence |
| 目标端网卡（响应端） | 按顺序处理请求，对目标机做 PCIe 读写 |
| 目标机内存里的 SQ | 存放 NVMe 命令，由 SSD 自己来取 |
| SSD 的 doorbell 寄存器 | 一旦被写入，SSD 就去 SQ 取命令 |
| SSD 的 DMA 引擎 | 读取 SQ 中的命令 |

### 6.1 直接写 doorbell 的问题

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

### 6.2 实际的做法：回读加 fence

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

### 6.3 相邻请求的顺序保证

| 相邻的一对 | 发送端 | 目标端网卡 | 需要的处理 |
|---|---|---|---|
| WRITE 之后 READ | 不会调换 | 按顺序处理，READ 能读到新数据 | 不需要 |
| READ 之后 WRITE | 没有 fence 时可以调换 | 按顺序处理 | WRITE 带 fence |
| WRITE 之后 WRITE | 不会调换 | 按顺序处理 | 不需要，但不保证第三方看到的顺序 |

这些保证描述的都是目标端网卡的视角。SSD 能否取到已经写入的命令，取决于平台 PCIe 的排序行为。

### 6.4 为什么连续两个 WRITE 不够

同一条 RC 队列上连续两个 WRITE 是保序的：目标端网卡先处理命令写入，再处理 doorbell 写入。对普通的内存写入来说这就够了，因为第一笔数据已经写进内存，之后任何读取都能得到新数据。

MFlashKV 的情况不同。doorbell 写入的不是内存，而是 SSD 的一个寄存器，它写入之后会触发另一个设备去读内存，也就是 SSD 的 DMA 引擎去取命令。这里需要保证先后的是下面两件事：

- SSD 能读到内存里的命令数据。
- SSD 看到 doorbell 被写入。

RC 的顺序保证只约束目标端网卡的处理顺序，没有覆盖第一件事。命令数据从网卡到内存、doorbell 从网卡到 SSD、SSD 的取命令请求从 SSD 到内存，走的是三条不同的路径，RDMA 规范没有对这三条路径之间的先后做出承诺。

在很多机器上，连续两个 WRITE 很可能不会出问题，因为网卡按顺序发出 PCIe 写入，命令数据通常会先到内存。但这取决于 PCIe 拓扑：两笔写入可能停在路径上不同位置的缓冲区里，而 SSD 的读取请求走的是另一条路。RDMA 规范和 PCIe 规范都没有对这种跨路径的先后给出保证。

回读的作用是把这种依赖平台的隐式顺序，换成有一次明确确认的顺序。读响应回来，说明命令数据已经写到了可被读回的位置，doorbell 在这之后才发出。它比连续两个 WRITE 更可靠，但 SSD 最终能否取到数据，仍然取决于平台的 PCIe 行为。

---

## 7. NPU 路径上 AIV、UDMA 和 SSD 的交互

第 3 节把 UDMA 画成一个整体，这一节把它展开。AIV 的读写指令只能访问 NPU 显存，主机内存里的所有东西都要靠 UDMA 引擎去访问。因此 NPU 路径上有两层队列，每层都有自己的 SQ、CQ 和 doorbell。

### 7.1 两层队列

| | 第一层，UDMA 的队列 | 第二层，NVMe 的队列 |
|---|---|---|
| 位置 | NPU 显存，doorbell 是 UDMA 引擎的寄存器 | 主机内存，doorbell 是 SSD 的寄存器 |
| SQ 里放什么 | 搬运请求，每条 64 字节，写明读写方向、远端地址、本地地址和长度 | NVMe 命令，每条 64 字节 |
| CQ 里放什么 | 搬运请求的完成项 | NVMe 命令的完成项 |
| 谁写 SQ | AIV 直接写 | UDMA 按搬运请求写入 |
| 谁敲 SQ doorbell | AIV 直接写 | UDMA 去写 |
| 谁读 CQ | AIV 直接轮询 | UDMA 拷到 NPU 显存，AIV 检查副本 |
| 谁敲 CQ doorbell | AIV 每取走一条完成项就写一次 | AIV 让 UDMA 去写，每批请求一次 |

第二层队列对 AIV 来说是够不着的。AIV 每要读写一次主机内存，都要在第一层队列上发起一次传输，并等 UDMA 的 CQ 出现完成项。

### 7.2 系统架构图

```mermaid
flowchart LR
    subgraph SG1["NPU"]
        APP["应用<br/>ACL stream"]
        SUB["提交 kernel<br/>每条链路一个 AIV"]
        FIN["完成 kernel<br/>每条链路一个 AIV"]
        UQ["NPU 显存<br/>UDMA 的 SQ 和 CQ"]
        LOC["NPU 显存<br/>命令暂存、CQ 副本、数据页、IoStatus"]
        UDMA["UDMA 引擎"]
    end
    subgraph SG2["主机，与 NPU 在同一台机器"]
        EP["CPU 侧的 URMA 端点<br/>导出 5 个区域"]
        MEM["主机内存<br/>SQ、CQ、数据槽"]
        DB["SSD 的 doorbell 寄存器<br/>SQ 和 CQ 各一个"]
        SSD["SSD 控制器<br/>DMA 引擎"]
    end

    APP -->|"1 submit_batches"| SUB
    SUB -->|"2 准备好 NVMe 命令"| LOC
    SUB -->|"3 把搬运请求写进 UDMA 的 SQ"| UQ
    SUB -->|"4 敲 UDMA 的 SQ doorbell"| UDMA
    UDMA -->|"5 从 SQ 取出搬运请求"| UQ
    UDMA -->|"6 按请求访问导出的区域"| EP
    EP -->|"把命令写入 SQ"| MEM
    EP -->|"写 SQ doorbell"| DB
    DB -->|"7 通知取命令"| SSD
    SSD -->|"8 读取 SQ 中的命令"| MEM
    SSD ==>|"9 数据 DMA 到数据槽，并写 CQ"| MEM
    UDMA -->|"10 写完成项"| UQ
    SUB -->|"11 轮询 UDMA 的 CQ"| UQ
    APP -->|"12 finish_batches"| FIN
    FIN -->|"13 写搬运请求并敲 UDMA 的 SQ doorbell"| UDMA
    UDMA ==>|"14 把 CQ 和数据页拷进显存"| LOC
    FIN -->|"15 检查 CQ 副本"| LOC
    FIN -->|"16 写搬运请求，让 UDMA 敲 CQ doorbell"| UDMA
    FIN -->|"17 写入每个请求的 IoStatus"| LOC
    LOC -->|"18 应用读取结果"| APP
```

图中的第 3 到 5 步、第 10 步和第 11 步是一轮完整的 UDMA 传输。提交阶段要重复三轮，完成阶段重复的次数更多。

### 7.3 时序图：提交阶段

```mermaid
sequenceDiagram
    autonumber
    participant Sub as 提交 kernel<br/>AIV
    participant UQ as UDMA 的 SQ 和 CQ<br/>NPU 显存
    participant UDMA as UDMA 引擎
    participant Mem as 主机内存<br/>SQ
    participant DB as SSD 的 doorbell 寄存器

    Note over Sub,DB: 第一步，把一批 NVMe 命令写入 SQ
    Sub->>UQ: 在显存里准备好命令，再把搬运请求写进 UDMA 的 SQ
    Sub->>UDMA: 敲 UDMA 的 SQ doorbell
    UDMA->>UQ: 取出搬运请求
    UDMA->>Mem: 把命令写入 NVMe 的 SQ
    UDMA->>UQ: 写一条完成项
    loop 直到完成项的归属位翻转，最多读 100 万次
        Sub->>UQ: 读 UDMA 的 CQ
    end
    Sub->>UDMA: 写 UDMA 的 CQ doorbell

    Note over Sub,Mem: 第二步，回读 SQ，同样是一次完整的传输
    Sub->>UDMA: 敲 UDMA 的 SQ doorbell
    UDMA->>Mem: 读出 SQ 的一个字
    UDMA->>UQ: 写一条完成项
    Sub->>UQ: 轮询 UDMA 的 CQ
    Sub->>UDMA: 写 UDMA 的 CQ doorbell

    Note over Sub,DB: 第三步，敲 SQ doorbell，同样是一次完整的传输
    Sub->>UDMA: 敲 UDMA 的 SQ doorbell
    UDMA->>DB: 写 SQ doorbell
    UDMA->>UQ: 写一条完成项
    Sub->>UQ: 轮询 UDMA 的 CQ
    Sub->>UDMA: 写 UDMA 的 CQ doorbell
    Note over Sub,DB: 提交阶段结束，全程没有等待 SSD
```

三轮传输之间是串行的，上一轮的完成项取走之后才发起下一轮。GPU 路径把这三个操作连成一串 WQE 交给网卡，这里没有这样做。

### 7.4 时序图：完成阶段

```mermaid
sequenceDiagram
    autonumber
    participant Fin as 完成 kernel<br/>AIV
    participant Loc as NPU 显存<br/>CQ 副本、数据页、IoStatus
    participant UDMA as UDMA 引擎
    participant Mem as 主机内存<br/>CQ、数据槽
    participant DB as SSD 的 doorbell 寄存器

    loop 副本里还有没取走的完成项时重读，未就绪的次数最多 max_polls 次
        Fin->>UDMA: 写搬运请求，读一段 NVMe 的 CQ，敲 UDMA 的 SQ doorbell
        UDMA->>Mem: 读 CQ
        UDMA->>Loc: 把完成项拷到 CQ 副本
        Fin->>UDMA: 轮询 UDMA 的 CQ，取走后写 CQ doorbell
        Fin->>Loc: 检查副本的阶段位、命令号和状态码
    end
    alt 读操作
        Fin->>UDMA: 一次写多个搬运请求读数据页，只有最后一个请求完成通知
        UDMA->>Mem: 读数据槽
        UDMA->>Loc: 数据页写入请求指定的地址
        Fin->>UDMA: 整组只轮询一次
    else 写操作
        Note over Fin,Loc: 不搬数据，数据在提交阶段已经写进数据槽
    end
    Fin->>UDMA: 写搬运请求，敲 SSD 的 CQ doorbell
    UDMA->>DB: 写 CQ doorbell
    Fin->>UDMA: 轮询 UDMA 的 CQ
    Fin->>Loc: 每个请求的状态写入 IoStatus
    Note over Fin,Mem: 重读次数用完仍有未完成的请求时，链路被标记为故障
```

AIV 等待的对象始终是 UDMA 的 CQ。SSD 是否处理完命令，是从拷回显存的 CQ 副本里看出来的。

### 7.5 时序图：写操作的提交阶段

写操作要把数据搬过去之后才能发命令，所以提交阶段比读操作多一步。

```mermaid
sequenceDiagram
    autonumber
    participant Sub as 提交 kernel<br/>AIV
    participant Loc as NPU 显存<br/>数据页、命令暂存
    participant UDMA as UDMA 引擎
    participant Mem as 主机内存<br/>数据槽、SQ
    participant DB as SSD 的 doorbell 寄存器

    loop 对这一批里的每个请求，各等一次完成
        Sub->>UDMA: 写搬运请求，把一页数据写到对应的数据槽
        UDMA->>Mem: 读显存里的数据页，写入数据槽
        Sub->>Sub: 轮询 UDMA 的 CQ，确认这一页写完
    end
    Sub->>Loc: 构造 NVMe 写命令，数据地址指向数据槽
    Sub->>UDMA: 把命令写入 SQ，回读 SQ，敲 SQ doorbell
    UDMA->>Mem: 命令写入 SQ
    UDMA->>DB: 写 SQ doorbell
    Note over Sub,DB: 这三步各自是一次完整的传输，和读操作相同
    Note over Mem: SSD 取到写命令后，从数据槽取数据，写入闪存
```

数据和命令经过的是同一个 UDMA 引擎、同一段顺序执行，数据页全部写完之后命令才写入 SQ，所以 SSD 取到命令时数据已经在数据槽里。

### 7.6 两边的 CQ doorbell 对照

两条路径都要敲两种 CQ doorbell，区别只在写法。

| | MFlashKV GPU 路径 | MFlashKV NPU 路径 |
|---|---|---|
| 被轮询的 CQ | 本地网卡的 CQ | UDMA 引擎的 CQ |
| 取走完成项后更新引擎 | 调用 DOCA 接口更新 doorbell record | 用 `st_dev` 指令直接写 UDMA 的 CQ doorbell |
| NVMe 的 CQ 怎么读 | RDMA READ 读进显存的 `nvme_cq_snapshot` | UDMA 拷进显存的 `snapshot` |
| SSD 的 CQ doorbell 怎么敲 | 一个 RDMA WRITE 的 WQE，和读 CQ 一起下发 | 一次单独的 UDMA 传输，等它完成 |

SSD 的 CQ doorbell 告诉 SSD 已经取走了多少条完成项，SSD 据此判断哪些 CQ 表项可以复用。完成项是否到来靠每条完成项里的阶段位判断，不靠 doorbell。
