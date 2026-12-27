---
layout: post
title: "From Screens to the Physical World: Native Omni Models and Real-Time Full-Duplex"
date: 2026-12-25
tags: [Omni-Modal, Full-Duplex, Embodied AI]
description: "GPT-6.3 Astra 与 Skydive 说明屏幕内的多模态交互已有清晰模板。往后看，下一代原生全模态基础模型怎么长出具身能力，下一代全双工怎么接入物理控制，以及 Physical AI 到底该长什么样。"
hidden: true
---

<p style="font-size:.9em;color:#718096"><strong>中文</strong> · <a href="/blog/2026/12/25/physical-full-duplex-en/">English</a></p>

---

**目录**

- [0. 引子：Astra 与 Skydive 之后，真正该问什么？](#sec-0)
- [1. 为什么两类模型不会简单合一，以及物理世界的四个难点](#sec-1)
- [2. 下一代原生全模态基础模型（Next-Gen Astra）会长什么样，怎么长出具身能力？](#sec-2)
- [3. 下一代实时全双工（Next-Gen Skydive）会长什么样，怎么接入具身控制？](#sec-3)
- [4. Physical AI 到底该长什么样？](#sec-4)

---

## 0. 引子：Astra 与 Skydive 之后，真正该问什么？ {#sec-0}

2026 年 12 月，OpenAI 在一周内接连放出了 **GPT-6.3 Astra**[^astra]、**GPT-Live-1.2**[^gpt-live-12] 和 **Skydive**[^skydive]，开源界很快跟出 Skydive Duo[^skydive-duo]、Skydive-Neo[^skydive-neo] 和 AeroDive[^aerodive]。

这组发布基本说明“屏幕内的多模态交互”已经有了比较清晰的技术模板：一边是 Moshi[^moshi] → Qwen2.5-Omni[^qwen-omni] / LongCat-Flash-Omni[^longcat-omni] / MiniCPM-o 4.5[^minicpmo] → Skydive / Skydive-Neo，把实时全双工推进到 100–300 ms 级的桌面操控；另一边是 GPT-6.3 Astra 第一次把原生音频（~20 tokens/s）与连续视频直接接进旗舰推理主干，配合 `video_read` 工具把 1 小时视频基准 LVBench 推到 90.6%，同时单题成本从 $5.11 降到 $0.26。

但如果只停留在复盘今天这些系统哪里不够，其实格局太小了。更值得想的是往前看三到五年：

1. **下一代 GPT-6.3 Astra 这样的原生全模态基础模型，究竟会演化成什么形态？它怎么长出真正的具身能力？**
2. **下一代 Skydive 这样的实时全双工模型，离开电脑屏幕之后会长成什么样？怎么跟高频物理控制融合？**
3. **把两条线合在一起看，Physical AI 最终到底应该怎么造？**

下面是我顺着第一性原理推出来的一套架构猜想。不一定全对，但尽量把每一层背后的物理、控制论和表征约束讲透。

![Inside the Screen (2024–2026): Digital-World Full-Duplex Converged Fast](/img/blog/physical-full-duplex/fig1_first_half_timeline.svg)

**caption**："2024–2026 屏幕内多模态系统的双线收敛：两条线各自跑通了数字世界，但走出屏幕后必须重新定义各自的能力边界与协作方式。"

---

## 1. 为什么两类模型不会简单合一，以及物理世界的四个难点 {#sec-1}

在畅想下一代之前，得先想清一个前提：**为什么连 OpenAI 自己都没有把 Astra 和 Skydive 合并成一个模型？**

我觉得这不只是算力还不够，而是底层存在两条绕不过去的矛盾：

- **思考时间（test-time compute）vs. 物理时间（wall-clock time）**：Astra 这类深度模型的核心威力，在于把思考时间从物理时间里解放出来——面对 1 小时视频，它可以暂停世界、用 `video_read` 反复跳回第 14 分钟高帧率重看、甚至写一段 Python 做频谱分析（比如靠单机位画面加击球声反推网球 3D 轨迹，或在社区安全测试里靠纸笔沙沙声还原手写内容[^astra-acoustic]）。它的计算是**非因果、可回溯、变长不设上限**的。而实时全双工与具身控制受制于**硬实时因果律**：世界每隔 20–80 ms 就往前走一格，不管你想没想完，必须在严格有界的常数时间内给出响应（$$\Delta t_{\text{compute}} < \Delta t_{\text{world}}$$）。
- **语义不变表征 vs. 物理保真表征**：慢大脑希望把多模态压成极低帧率、语义高度不变、便于长上下文检索的 token；物理交互恰恰需要保留相位、到达时间差、毫秒级接触瞬态和轨迹平滑性。

一旦离开屏幕（近场单麦、无遮挡 2D 画面、可 `Ctrl+Z` 撤回的离散点击、短会话、离线文件），四个现实约束会立刻把今天两类模型的短板同时暴露出来：

![Five Greenhouse Assumptions That Break Outside the Screen](/img/blog/physical-full-duplex/fig2_digital_vs_physical.svg)

**caption**："离开电脑屏幕后，单麦、无遮挡、可撤销、短会话、可倒带这五个默认前提同时失效。"

1. **单声道压扁了三维声场，也带来了隐私问题**：GPT-6.3 Astra 的 raw PCM 入口至今严格要求单声道（`mono, -ac 1`）。把 $$\mathbb{R}^3$$ 声场不可逆地投影到 1D 时间轴，直接抹掉了到达时间差（ITD）与电平差（ILD），把多人说话归属和视觉遮挡下的接触定位变成了病态逆问题——这正是为什么多麦阵列投影（Acoustic Video[^acoustic-video] 遮挡操作 +21.0%）、接触声（Audio-VLA[^audiovla] / ManiWAV[^maniwav] ≥3×）和端侧双耳注视分离（Look Once to Hear[^tsh]，GAP9 芯片 6.24 ms 处理 8 ms 音频块，+7.01 dB SI-SNRi）提升如此明显。同时，Astra System Card 也坦承直接吃原始环境音视频会导致个人隐私合规退化，因为单声道把旁人闲聊全混进了上下文。
2. **二阶惯性与延迟稳定界**：数字打断无记忆、零惯性；物理载体服从二阶动力学，总延迟 $$d$$ 直接吃掉相位裕度。MiniCPM-o 4.5 在弱网下打断延迟会从 542.7 ms 崩到 5,040.9 ms[^mitm]；AeroDive[^aerodive] 甚至直接用推理延迟和物理刹车距离推导出无人机最高安全航速。更微妙的是 Astra System Card 发现 24 小时 Persistent Mode 自主性变强后，*Respecting Warnings* 的顺从度反而略降——**强目标规划器天然抗拒中断，因此物理安全否决权绝不能留在慢大脑里。**
3. **无倒带因果流与“沉默即默认”**：现实世界没有进度条，全天候助手 90% 以上的时间最正确的动作是闭嘴，每时每刻都在权衡开口的信息增益与打扰代价（GPT-Live-1.2 的 `speech_eagerness`、Eyes Wide Open / ESTP[^estp] 动态压缩提 +19.2 pp ESTP-F1、Omni-AutoThink[^omniautothink] 自适应思考门控，以及 StreamForest[^streamforest] / ReKV[^rekv] 的有界流式记忆）。
4. **互联网视频的选择偏差与反事实缺失**：对照 Qwen2.5-Omni 与 VideoThinker[^videothinker] / LongVT[^longvt] / Video-R1[^videor1] 的配方，互联网视频可以平滑 scale 出更强的 Astra，但它天然存在**选择偏差**（没人上传 8 小时“什么都没发生”的录像）和**干预反事实缺失**（你看不到“早 50 ms 松力或早 0.5 秒提醒，世界会怎么变”）。

看清这四个约束之后，下面三个畅想就不是凭空画饼，而是顺着物理条件推出来的演化方向。

---

## 2. 下一代原生全模态基础模型（Next-Gen Astra）会长什么样，怎么长出具身能力？ {#sec-2}

今天的 GPT-6.3 Astra 本质上还是一个**“坐在玻璃罩里的全模态旁观者”**：它能听见单声道录音、看懂 2D 视频、调 `video_read` 倒带分析，甚至写代码算物理轨迹，但它既没有三维空间感，也没有“动手改变世界之后会发生什么”的因果直觉。

在我看来，下一代 Astra 级原生全模态基础模型会完成三次关键跃迁，并且**不会**通过直接输出 200 Hz 电机力矩来获得具身能力：

**第一，从“2D 视频 + 1D 单声道”进化为原生 4D 时空-声学世界模型。**
今天的多模态对齐（比如 TMRoPE）只对齐了时间轴 $$t$$；下一代原生底座需要把输入升级到统一物理时空坐标 $$(x, y, z, t)$$：把多视点/深度/第一视角位姿、空间多通道声场（声源方向 DOA + 接触声瞬态）和语言放进同一个 4D 世界表征里。模型不再只是“记住一帧帧平面像素”，而是在潜空间里维护一个带材质、质量和摩擦直觉的三维物理场景——看到一个塑料水杯被碰到边缘，不需要等到它落地，就能在潜空间里同时预演它的倾倒轨迹和撞击声。

**第二，从离线 `video_read` 进化为“内部物理推演 + 具身技能工具调用”。**
今天 Astra 最聪明的设计是把高成本视频采样外包给了 `video_read` 工具；下一代基础模型会把同一套“工具化推理”哲学搬进物理世界：
- 遇到不确定的物理操作时，它不是盲猜下一步动作，而是先在内部调用**世界模型推演（mental rollout）**——在潜空间里快速模拟“如果从侧面抓、力道偏大，杯子会不会打滑？”再把低风险方案挑出来；
- 遇到需要精密测量或跨分钟回溯的场景，它异步检索外部持久事件记忆（类似 StreamForest / ReKV），而不是把过去 8 小时的原始帧硬塞进注意力窗口。

**第三，它怎么真正长出具身能力？答案是“具身无关的潜动作与物理子目标层”，而不是直接回归关节角。**
为什么绝不应该让一个万亿参数的云端全模态底座直接吐出某台人形机器人的 40 维关节力矩？因为机器人本体千差万别（两指夹爪、五指灵巧手、四足、无人机、智能眼镜），直接绑死在特定关节空间里，模型就彻底失去了通用性，也吃不下互联网上海量的人类第一视角操作视频。

下一代 Astra 级基础模型加入具身能力的正确接口，是在**具身无关的物理中间层（embodiment-agnostic physical interface）**上统一监督：
- **空间轨迹与力学目标**：比如“右手食指与拇指在 3D 空间中沿哪条路径接近杯柄、预期在哪个时刻触发轻微接触声、施加多大的法向力与刚度先验”；
- **潜动作与标准化触觉状态（Latent Action & Canonical Force States）**：一方面从海量无标注人类第一视角视频 + 接触声中用逆动力学自监督学出通用物理变化 token，跨本体复用；另一方面，由于触觉硬件目前毫无标准（光学硅胶 GelSight、压阻、电容、霍尔阵列拓扑各异且有磨损漂移），云端慢大脑大概率**不会直接吃原始硬件触觉通道**，而是通过接口接入硬件无关的力学状态抽象（法向/切向力、打滑概率、物体软硬先验与触觉意外），在 4D 世界模型里把“视觉材质 + 接触声 + 力学硬度”对齐到同一个物理概念上。

换句话说，下一代 Astra 扮演的是**“通用物理世界大模型 + 具身规划与推理中枢”**：它真正懂三维几何、物理因果、接触声学和人类意图，能把任何复杂现实任务拆解成精确的 4D 物理子目标和谨慎先验，但把毫秒级肌肉控制和硬件适配留给下一层。

---

## 3. 下一代实时全双工（Next-Gen Skydive）会长什么样，怎么接入具身控制？ {#sec-3}

再看另一条线。今天的 Skydive 和 GPT-Live-1.2 还是**“屏幕里的快系统”**：监听单声道语音、看 2D 桌面流、输出流式语音和离散键鼠点击。

当它走向物理世界、接入具身智能，下一代 Full-Duplex 不会再只是“更低延迟的语音聊天模型”，而会演变成一个**端侧常驻的“多流连续传感器-运动全双工体（Sensorimotor Full-Duplex）”**——同时并行处理 `Listen + Look + Feel + Speak + Act`。

![The Hidden Isomorphism: Omni Full-Duplex and Dual-System VLA](/img/blog/physical-full-duplex/fig3_isomorphism.svg)

**caption**："语音全双工圈与具身 VLA 圈过去两年独立摸出了同一套多速率架构，连底层生成都收敛到了低步数 Flow Matching。"

具体来说，它大概会在四个地方发生明显变化：

**第一，把“流式发声”和“连续动作”统一到同一套因果连续动力学底座上。**
一个非常有意思的事实是：语音合成和机器人动作策略（比如 Physical Intelligence 的 $$\pi_0$$）这两年都不约而同地收敛到了低步数 **Flow Matching**。原因完全一样——声波和 50–200 Hz 机械臂关节轨迹都是高采样率的连续物理时间序列，稍微断一帧就是刺耳爆音或剧烈机械抖动。
下一代具身全双工的核心，就是把 **Real-Time Chunking (RTC)**[^rtc] 的思想从纯动作推广到**视听-动作联合流**：在推理延迟窗口 $$[0, d]$$ 内已经锁死的发声帧与关节轨迹作为前缀边值条件冻结，用前缀引导的 Flow Matching 同时平滑续写下一段语音和动作块，保证跨 chunk 切换时声学与运动学都满足 $$C^1$$ 连续。语音不再是外挂在机器人身上的独立 TTS 喇叭，而是和手眼协调、头部转向、视线注视共时钟的同一个连续输出流。

**第二，前端原生内建“空间声学定向 + 触觉与接触声的完整力学谱”。**
端侧全双工层运行在眼镜或机身几瓦到几十瓦的本地 NPU/GPU 上（类似 Figure Helix 02[^helix] 用 ~7.08B 在机身嵌入式 GPU 跑出 7–9 Hz → 200 Hz → 1 kHz 三级时钟）。最前端不是裸麦克风直连，而是两条并行的物理感知通道：
- **空间语音定向**：毫秒级多麦波束成形 + 视线绑定（Look Once to Hear 路线），把目标说话人从嘈杂人群里切出来，旁人隐私在端侧直接丢弃；
- **触觉 + 接触音频的完整接触力学谱**：视觉本质上是运动学传感器，看不出稳稳捏住的鸡蛋再加 0.5 N 会不会碎。触觉一定会加入端侧快回路，而且它和接触音频其实是**同一物理接触的两个互补频段**——**触觉与本体力矩覆盖 0–50 Hz 的静态握力、切向剪切、压力分布与软硬（麦克风对静态力完全失明）**；**接触音频覆盖 50 Hz–20 kHz 的高频微振与瞬态（微滑移、卡扣声、脆裂——30–60 Hz 的光学硅胶触觉抓不住，而廉价压电接触麦轻而易举）**。两者在端侧 50–1000 Hz 回路里原生直连，不绕道云端，就能在 20 ms 内完成防滑增压或碰人卸力的“脊髓级反射”（短期在灵巧手电子皮肤解决耐磨与走线前，关节力矩 + 廉价接触麦也会是最务实的过渡组合）。

**第三，统一的“沉默 / 开口 / 唤醒”门控成为常驻一等公民。**
下一代全双工模型默认处于极低功耗的“静默观察态”——90% 以上时间既不说话、也不唤醒云端慢大脑，只用极低码率的流式表征（类似我们在 ALMTokenizer[^almtokenizer] 和 UniAudio 2.0[^uniaudio2] 里探索的语义-声学解耦紧凑表征）维持眼前几秒的高精局部窗。只有当预测到需要主动提醒、危险逼近或用户目光+语音定向呼唤时，门控才瞬间拉高采样帧率并接管发声。

**第四，共享抢占总线（Unified Preemption Bus）：打断一句话 = 平滑重规划一个动作。**
过去 ELLSA[^ellsa]（ICLR 2026）把听说看做硬塞进单体模型，结果边说边做互相分心，打断也只停留在吐一个离散 `"Action Cancelled"` token。下一代具身全双工里，语音与动作共享一条 5–80 ms 的端侧抢占总线：当人突然喊出一句“停！”或者“轻一点！”，快系统不等云端慢大脑审批，在 50 ms 内同步压低/切转语音回复、并把急停或减力约束直接注入 RTC 动作流的前缀条件里，实现受动力学约束的平滑减速与让力。

---

## 4. Physical AI 到底该长什么样？ {#sec-4}

把上面两节拼在一起，**Physical AI 到底该咋造**，轮廓其实已经很清楚了。

我认为它既不会是“一个巨型单体 Transformer 从像素和波形直接端到端吐出 200 Hz 力矩”（违背思考时间 vs. 物理时间的硬冲突，也会在多频率梯度冲突里互相拖垮），也不会永远停留在今天这种“两个互不相识的冻结模型靠一层薄 CrossLink 递纸条”的权宜方案上。

为什么今天的冻结桥接（Skydive Duo[^skydive-duo] / Skydive-Neo[^skydive-neo]）只是过渡态？因为信息论里的**数据处理不等式**摆在那里：

$$I\!\left(X;\,\mathrm{Bridge}(Z)\right) \le I(X;\,Z)$$

如果冻结的慢大脑在预训练时为了追求语义不变性，已经把 20 ms 的玻璃杯微滑声或对方语气的轻微犹豫当成噪声扔掉了；而冻结的动作策略在安静视觉环境里训练，压根没有为声学微扰留出潜空间自由度——那单向薄桥接无论怎么微调，都不可能凭空恢复已经被丢掉的物理互信息。

**我心目中成熟形态的 Physical AI，是一套围绕“双向物理-语义接口”协同训练的有机双速系统：**

![Physical AI: Native Omni Reasoning × Real-Time Full-Duplex](/img/blog/physical-full-duplex/fig4_physical_architecture.svg)

**caption**："成熟 Physical AI 的双速协同蓝图：Next-Gen Astra 级 4D 原生全模态世界大脑负责慢思考与规划，Next-Gen Full-Duplex 端侧实时体负责空间感知、主动沉默与 5–80 ms 听说动闭环，两者通过双向物理-语义接口与意外唤醒机制耦合。"

整个系统由三块紧密咬合的部分构成：

1. **云端/高算力侧：Next-Gen Native Omni World Model（0.2–5 Hz，变长思考）**
   负责 4D 物理世界理解、长时持久记忆（事件树 + 可检索 KV-Cache）、内部物理推演、工具/代码调用与任务规划。它必须**原生听得懂空间/接触声学、看得懂连续三维视频**，而不是纯文本 LLM 外挂 ASR。
2. **端侧机身/眼镜：Next-Gen Physical Full-Duplex Core（10–200 Hz，硬实时）**
   负责多麦空间定向与隐私过滤、极低码率流式表征、沉默/唤醒门控、统一 Flow Matching + RTC 的语音与运动控制，以及独立于慢大脑的 5–80 ms 安全抢占否决权。
3. **最关键的粘合层：协同设计的双向接口与“意外唤醒（Surprise-Driven Escalation）”机制**
   两个系统不再是各自独立训完再硬凑，而是围绕同一套**解耦的物理-语义瓶颈**联合对齐：
   - **自上而下（慢大脑 → 快身体）**：下发的不是粗糙自然语言，而是带时空坐标的 **4D 潜动作子目标、接触力/谨慎先验（比如“这是装满热水的玻璃杯，握力容错极小”）、对话意图与注意力焦点**；
   - **自下而上（快身体 → 慢大脑）**：平时 95% 的平稳执行根本不打扰慢大脑，只往持久记忆里写压缩事件摘要；一旦端侧快系统检测到**物理预测误差 / 意外（physical surprise）**——比如预期该响“咔哒”声却没响、手上传来异常滑移频率、或者人的语气突然变得犹豫——立刻把这一小段高保真声学+视觉+触觉切片推给慢大脑唤醒重规划。

这套架构还有一个天然的好处：它直接指明了破解物理世界数据墙的**三层数据飞轮**。
- **第一层（互联网 + 人类第一视角 4D 数据）**：喂大 Next-Gen Astra 的物理常识、声学-视觉因果和具身无关潜动作先验；
- **第二层（高保真声学-物理仿真器）**：专门补齐互联网没有的反事实数据——在仿真里低成本合成碰撞声、滑移摩擦声、弱网丢包、突发危险和“95% 时间该闭嘴”的主动沉默奖励；
- **第三层（真实部署的意外回流闭环）**：真正跑在眼镜和机器人上的双速系统，天然自带最值钱的数据过滤器——不需要把 24 小时无聊录像全传回云端，只需要把每次触发 **physical surprise、人类紧急 barge-in、以及安全抢占接管** 的那几秒多通道切片回流，持续反哺慢大脑的世界模型和快系统的策略边界。

---

回到开头：2026 年底的 GPT-6.3 Astra 和 Skydive，说明面向屏幕的多模态交互已经基本有了清晰模板。往物理世界走，真正的挑战在于把**“深度理解世界”**和**“在真实时间里安全行动”**重新接进同一个系统——原生全模态基础模型决定它能看多远、想多深，实时全双工具身系统决定它能多稳、多自然地活在当下。两者缺一不可，也都会在这个过程里长出和今天截然不同的形态。

---

这篇笔记算是我在 2026 年底对下一代多模态和 Physical AI 架构的一次系统畅想，里面有很多大胆猜想，尤其是具身动力学和世界模型接口这块我也在持续学习与修正。非常欢迎同行来讨论、反驳或者分享你的判断——X（推特）[@dcyang98](https://x.com/dcyang98)、邮箱 [dcyang@se.cuhk.edu.hk](mailto:dcyang@se.cuhk.edu.hk)，或 GitHub [@yangdongchao](https://github.com/yangdongchao)。

---

### 参考文献

[^astra]: OpenAI, "GPT-6.3 Astra", System Card & Responses API docs (~20 tokens/s mono PCM, `video_read`, LVBench 90.6% at $0.26/query, 24h Persistent Mode), Dec 11, 2026.
[^astra-acoustic]: Community security evaluations demonstrating handwriting acoustic decoding with GPT-6.3 Astra (native audio + code execution), Dec 2026.
[^gpt-live-12]: OpenAI, "GPT-Live-1.2" (native full-duplex audio-video Live Sessions API & `speech_eagerness`), Dec 2026.
[^skydive]: OpenAI, "Introducing Skydive: Real-time computer use at the speed of thought", Dec 14, 2026.
[^skydive-duo]: Yu et al., "Skydive Duo: Bridge, Don't Swallow — Differentiable Latent Bridging for Drift-Free Multimodality and Full-Duplex Speech", Dec 2026. https://arxiv.org/abs/2612.27098
[^skydive-neo]: Yu et al., "Skydive-Neo: An Open-Source Native Full-Duplex Voice Computer-Use Agent", Dec 2026. https://arxiv.org/abs/2612.36607
[^aerodive]: Lou et al., "AeroDive: Skydive as a Zero-Shot Pilot for Aerial Vision-Language Navigation", Dec 2026. https://arxiv.org/abs/2612.30655
[^moshi]: Défossez et al., "Moshi: a speech-text foundation model for real-time dialogue", Kyutai, 2024. https://arxiv.org/abs/2410.00037
[^qwen-omni]: Xu et al., "Qwen2.5-Omni Technical Report", Alibaba, 2025. https://arxiv.org/abs/2503.20215
[^longcat-omni]: Meituan LongCat Team, "LongCat-Flash-Omni Technical Report", 2025. https://arxiv.org/abs/2511.00279
[^minicpmo]: OpenBMB, "MiniCPM-o 4.5" (Omni-Flow unified temporal streaming), 2026.
[^acoustic-video]: "Acoustic Video" microphone-array-to-image-plane audio-visual perception for occluded contact-rich manipulation, 2025–2026.
[^audiovla]: "Audio-VLA: Integrating Contact Audio into Vision-Language-Action Models", Nov 2025. https://arxiv.org/abs/2511.09958 (see also HEAR `2603.16086`, ListenVLA `2610.16313`).
[^maniwav]: Liu et al., "ManiWAV: Learning Robot Manipulation from In-the-Wild Audio-Visual Data", 2024. https://arxiv.org/abs/2406.19464
[^tsh]: Veluri et al., "Look Once to Hear: Target Speech Hearing with Noisy Examples", CHI 2024.
[^mitm]: "The Model in the Middle: Toward AI-Native Real-Time Communication" (network-conditioned MiniCPM-o 4.5 barge-in latency study), 2026.
[^estp]: "Eyes Wide Open: Ego Proactive Video-LLM for Streaming Video" (ESTP & ESTP-Bench), NeurIPS 2025. https://arxiv.org/abs/2510.14560
[^omniautothink]: Yang et al., "Omni-AutoThink: Adaptive Multimodal Reasoning via Reinforcement Learning", 2025. https://arxiv.org/abs/2512.03783
[^streamforest]: "StreamForest: Efficient Online Video Understanding with Persistent Event Memory", NeurIPS 2025 Spotlight. https://arxiv.org/abs/2509.24871
[^rekv]: Di et al., "Streaming Video Question-Answering with In-context Video KV-Cache Retrieval" (ReKV), ICLR 2025. https://arxiv.org/abs/2503.00540
[^videothinker]: "VideoThinker: Bootstrapping Agentic Video Tool-Use Trajectories in Caption Space", Jan 2026. https://arxiv.org/abs/2601.15724
[^longvt]: "LongVT: Incentivizing 'Thinking with Long Videos' via Native Tool Calling", Nov 2025. https://arxiv.org/abs/2511.20785
[^videor1]: Feng et al., "Video-R1: Reinforcing Video Reasoning in MLLMs", 2025. https://arxiv.org/abs/2503.21776
[^helix]: Figure AI, "Helix: A Vision-Language-Action Model for Generalist Humanoid Control" (and Helix 02), 2025–2026.
[^rtc]: Black, Galliker & Levine, "Real-Time Execution of Action Chunking Flow Policies" (RTC), NeurIPS 2025. https://arxiv.org/abs/2506.07339
[^ellsa]: "ELLSA: End-to-end Listen, Look, Speak and Act", ICLR 2026. https://arxiv.org/abs/2510.16756
[^almtokenizer]: Yang et al., "ALMTokenizer: A Low-bitrate and Semantic-rich Audio Codec Tokenizer for Audio Language Modeling", ICML 2025. https://arxiv.org/abs/2504.10344
[^uniaudio2]: Yang et al., "UniAudio 2.0: A Unified Audio Language Model with Text-Aligned Factorized Audio Tokenization", NeurIPS 2026. https://arxiv.org/abs/2602.04683
