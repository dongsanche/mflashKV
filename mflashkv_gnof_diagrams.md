# MFlashKV 与 GNoF 的 I/O 路径对比图

三张时序图分别表示 MFlashKV 的 GPU 路径、MFlashKV 的 NPU 路径和 GNoF。图用 Mermaid 绘制，需要支持 Mermaid 的查看器（GitHub、VS Code 的 Mermaid 插件、Typora 等）。

图中灰色底的部分只在建立连接时执行一次，之后不再参与 I/O。

---

## 1. MFlashKV 的 GPU 路径

- CPU 只在目标端做初始化，数据路径上没有任何 CPU 参与。
- GPU 上有两个 kernel：`issue` 负责提交，`finish` 负责完成。两者之间应用可以运行其他计算。
- SSD 可以在另一台机器上，通过 RoCEv2 访问。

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
