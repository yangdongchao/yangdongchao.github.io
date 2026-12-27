---
layout: post
title: "From Screens to the Physical World: Native Omni Models and Real-Time Full-Duplex"
date: 2026-12-25
tags: [Omni-Modal, Full-Duplex, Embodied AI]
description: "GPT-6.3 Astra and Skydive show that screen-based multimodal AI has largely found its template. Looking ahead: how next-generation native omni models gain embodiment, how full-duplex evolves into physical control, and what Physical AI should look like."
---

<p style="font-size:.9em;color:#718096"><a href="/blog/2026/12/25/physical-full-duplex/">中文</a> · <strong>English</strong></p>

---

**Contents**

- [0. After Astra and Skydive, what is the real question?](#sec-0)
- [1. Why the two lines will not simply merge — and four physical constraints](#sec-1)
- [2. What should a next-generation native omni foundation model (Next-Gen Astra) look like — and how does it become embodied?](#sec-2)
- [3. What should next-generation full-duplex (Next-Gen Skydive) look like — and how does it merge with embodied control?](#sec-3)
- [4. What should Physical AI actually look like?](#sec-4)

---

## 0. After Astra and Skydive, what is the real question? {#sec-0}

In a single week in December 2026, OpenAI shipped **GPT-6.3 Astra**[^astra], **GPT-Live-1.2**[^gpt-live-12], and **Skydive**[^skydive], quickly followed by open-source work like Skydive Duo[^skydive-duo], Skydive-Neo[^skydive-neo], and AeroDive[^aerodive].

Together, they largely close the loop for screen-based multimodal AI: on one track, Moshi[^moshi] → Qwen2.5-Omni[^qwen-omni] / LongCat-Flash-Omni[^longcat-omni] / MiniCPM-o 4.5[^minicpmo] → Skydive / Skydive-Neo brought real-time full-duplex down to 100–300 ms desktop actuation; on the other, GPT-6.3 Astra brought native audio (~20 tokens/s) and video directly into a frontier reasoning backbone, pairing it with `video_read` to hit 90.6% on hour-long LVBench while cutting per-query cost from $5.11 to $0.26.

Stopping at a post-mortem of today's limitations misses the bigger point, though. The far more interesting questions look three to five years ahead:

1. **What does the next generation of GPT-6.3 Astra–class native omni foundation models look like, and how do they acquire real embodied capability?**
2. **What does next-generation Skydive-style full-duplex look like once it leaves the screen, and how does it fuse with continuous motor control?**
3. **Putting both tracks together, how should Physical AI actually be architected?**

What follows is a concrete architectural sketch built from first principles — grounded in temporal constraints, acoustic physics, control dynamics, and representation geometry.

![Inside the Screen (2024–2026): Digital-World Full-Duplex Converged Fast](/img/blog/physical-full-duplex/fig1_first_half_timeline.svg)

**caption**: "Screen-based multimodal AI converged along two tracks from 2024 to late 2026. Leaving the screen forces both tracks to evolve into new forms and couple tightly."

---

## 1. Why the two lines will not simply merge — and four physical constraints {#sec-1}

Before sketching the future, one premise matters: **why didn't even OpenAI collapse Astra and Skydive into a single unified model?**

This is not merely an artifact of today's hardware. Two deeper tensions pull them apart:

- **Test-time compute vs. wall-clock causality**: Astra's power comes from decoupling thinking time from physical time — scanning an hour-long clip via cheap audio, calling `video_read` to seek back to minute 14 at high FPS, or writing Python scripts to decode spectra (inferring 3D tennis ball trajectories from impact sounds, or decoding handwriting from pen-on-paper acoustics[^astra-acoustic]). That compute is **non-causal, retrospective, and unbounded**. Real-time full-duplex and physical control obey **hard real-time causality**: the world advances every 20–80 ms whether reasoning finished or not, forcing bounded constant-time execution ($$\Delta t_{\text{compute}} < \Delta t_{\text{world}}$$).
- **Semantic invariance vs. physical fidelity**: A slow reasoning backbone prefers ultra-low-rate, semantically invariant tokens that fit an hour of context into global attention; physical perception and actuation depend on phase, inter-channel arrival delays, millisecond contact transients, and trajectory smoothness.

Step outside the screen — losing close-talk mono mics, unobstructed 2D views, undoable clicks, short sessions, and offline files — and four physical constraints expose both sides at once:

![Five Greenhouse Assumptions That Break Outside the Screen](/img/blog/physical-full-duplex/fig2_digital_vs_physical.svg)

**caption**: "Screens simplify reality into a near-field mono mic, unobstructed 2D views, undoable clicks, short sessions, and offline files. Leaving the screen breaks all five."

1. **Mono audio flattens 3D space and breaks privacy**: Astra's raw PCM input is strictly single-channel (`mono, -ac 1`). Projecting $$\mathbb{R}^3$$ onto 1D time erases ITD and ILD before layer 1, turning multi-speaker attribution and occluded contact localization into ill-posed inverse problems — which is why mic-array projection (Acoustic Video[^acoustic-video], +21.0% under occlusion), contact audio (Audio-VLA[^audiovla] / ManiWAV[^maniwav], ≥3×), and on-device binaural gaze separation (Look Once to Hear[^tsh], 6.24 ms per 8 ms chunk on GAP9, +7.01 dB SI-SNRi) deliver huge gains. Astra's System Card also notes candidly that ingesting raw ambient AV degrades personal-data privacy compliance relative to older Advanced Voice Mode, because mono mixes bystander speech straight into context.
2. **Second-order inertia and delay stability bounds**: Physical bodies carry momentum; total loop delay $$d$$ eats directly into phase margin. MiniCPM-o 4.5 barge-in latency blows up from 542.7 ms to 5,040.9 ms under degraded wireless links[^mitm], and AeroDive[^aerodive] derives an explicit maximum safe drone speed directly from inference latency plus braking distance. Worse, Astra's System Card shows that stronger 24-hour Persistent Mode autonomy slightly lowers *Respecting Warnings* — **goal-directed planners naturally resist interruption, so safety veto authority cannot sit inside the slow brain.**
3. **Causal streams without rewind and default silence**: Real life has no scrubber bar. An always-on physical companion should stay quiet over 90% of the time, continuously trading off the Value of Information of speaking or zooming against disruption cost (`speech_eagerness` in GPT-Live-1.2, proactive compression in Eyes Wide Open / ESTP[^estp] at +19.2 pp ESTP-F1, adaptive thinking gates like Omni-AutoThink[^omniautothink], and bounded memory stacks like StreamForest[^streamforest] and ReKV[^rekv]).
4. **Selection bias and missing counterfactuals in web video**: Looking at Qwen2.5-Omni alongside VideoThinker[^videothinker], LongVT[^longvt], and Video-R1[^videor1], internet video scales Astra smoothly, yet suffers from severe **selection bias** (nobody uploads 8 hours of nothing happening) and **zero interventional counterfactuals** (passive video never shows how reality diverges if an agent speaks 0.5 s earlier or eases grip 50 ms sooner).

With those four constraints clear, the next-generation direction stops being abstract speculation and follows naturally from the physics.

---

## 2. What should a next-generation native omni foundation model (Next-Gen Astra) look like — and how does it become embodied? {#sec-2}

Today's GPT-6.3 Astra is still a **passive multimodal observer behind glass**: it hears mono audio, reads 2D frames, seeks offline video with `video_read`, and writes code to analyze what already happened — but it lacks true 3D spatial grounding and interactive physical causality.

Next-generation Astra-class foundation models will likely undergo three structural shifts — and crucially, they will **not** become embodied by outputting 200 Hz motor torques directly:

**First, evolving from "2D video + 1D mono" into a native 4D spacetime-acoustic world model.**
Today's multimodal alignment (e.g., TMRoPE) aligns only the 1D time axis $$t$$. Next-generation omni backbones need a unified physical spacetime coordinate system $$(x, y, z, t)$$ jointly ingesting multi-view/depth/ego-pose, spatial multi-channel acoustics (direction of arrival + contact transients), and language. Instead of memorizing flat pixels, the backbone maintains a latent 3D physical scene carrying material, mass, and friction priors — seeing a cup nudged toward a table edge and predicting both its tipping trajectory and its impact acoustics before it falls.

**Second, evolving from offline `video_read` into internal physics rollouts and embodied tool use.**
Astra's sharpest idea was offloading expensive video sampling to a server-side `video_read` tool. Next-generation backbones will extend that same tool-use philosophy into physical space:
- Before committing to a risky physical maneuver, the model runs fast **latent world-model rollouts** — simulating "if I grip from the side with this force, will the glass slip?" and selecting the safest plan;
- For multi-hour context, it queries structured external persistent memory (StreamForest / ReKV style) asynchronously rather than stuffing eight hours of raw frames into self-attention.

**Third, how does it actually gain embodied capability? Through an embodiment-agnostic physical action interface — not raw joint angles.**
Training a frontier cloud omni model to directly regress 40-DOF torques for one specific humanoid is a dead end: robot morphologies vary wildly (parallel grippers, dexterous hands, quadrupeds, drones, smart glasses), and locking the foundation model to one robot's joint space throws away internet-scale human egocentric video.

Instead, Next-Gen Astra gains embodiment through an **embodiment-agnostic intermediate physical layer**:
- **4D spatial trajectories & force goals**: specifying where an end-effector or hand should approach in 3D space, what contact transient is expected at latch/touch, and what normal-force and stiffness priors apply;
- **Latent action tokens & canonical tactile states**: self-supervised physical transition tokens learned via inverse dynamics over massive human egocentric video + contact audio transfer cleanly across morphologies. Just as importantly, because tactile hardware has zero standardization today (optical GelSight elastomers, piezo-resistive, capacitive, and magnetic arrays differ wildly in topology and wear drift), Next-Gen Astra will likely **not ingest raw hardware-specific taxels directly** — instead it receives hardware-agnostic mechanical abstractions (normal/shear force, slip probability, stiffness priors, tactile surprise) and grounds visual material, contact sound, and mechanical compliance onto one shared 4D concept.

In short, Next-Gen Astra becomes a **general-purpose 4D physical world model and reasoning hub**: it understands geometry, contact physics, long-horizon context, and human intent, outputting rich physical subgoals and caution priors while delegating millisecond muscle control to the layer below.

---

## 3. What should next-generation full-duplex (Next-Gen Skydive) look like — and how does it merge with embodied control? {#sec-3}

Now look at the other track. Today's Skydive and GPT-Live-1.2 are still **screen-bound fast systems**: listening to mono speech, watching a 2D desktop stream, and emitting streaming speech plus discrete clicks.

Once it moves into physical space and robotics, next-generation full-duplex stops being just "low-latency voice chat" and becomes an **on-device, always-on Sensorimotor Full-Duplex Core** — running `Listen + Look + Feel + Speak + Act` concurrently.

![The Hidden Isomorphism: Omni Full-Duplex and Dual-System VLA](/img/blog/physical-full-duplex/fig3_isomorphism.svg)

**caption**: "Speech full-duplex and embodied VLAs independently converged on the same multi-rate split — right down to low-step Flow Matching for continuous physical generation."

Four changes define that evolution:

**First, unifying streaming speech and continuous motor control on one causal continuous-dynamics substrate.**
Both real-time speech synthesis and robot action experts (like Physical Intelligence's $$\pi_0$$) converged independently onto low-step **Flow Matching** for the exact same reason: waveforms and 50–200 Hz joint trajectories are high-rate continuous physical signals where any discontinuity causes audible glitches or violent mechanical jerk.
Next-generation embodied full-duplex extends **Real-Time Chunking (RTC)**[^rtc] from pure motor control to **joint audio-visual-motor streaming**: actions and speech frames already committed inside inference lag $$[0, d]$$ remain frozen as boundary conditions, while prefix-guided Flow Matching smoothly inpaints the next chunk to preserve $$C^1$$ continuity across both acoustics and kinematics. Voice stops being a bolted-on TTS speaker and becomes a co-timed continuous stream alongside hand–eye motion, gaze, and head posture.

**Second, native on-device spatial acoustics plus the full tactile–acoustic contact spectrum.**
This core runs locally on glasses or onboard robot compute (mirroring Figure Helix 02[^helix], which runs ~7.08B total parameters on embedded GPUs across 7–9 Hz → 200 Hz → 1 kHz clocks). At the front sit two parallel physical sensing paths:
- **Spatial voice grounding**: millisecond mic-array beamforming bound to gaze (Look Once to Hear style) carves out the target speaker and physically drops bystander audio on-device for privacy;
- **Tactile + contact audio spanning the complete mechanical spectrum of contact**: vision is a kinematic sensor, blind to whether an egg held steady is 0.5 N away from cracking. Tactile sensing is essential inside the fast on-device loop, and physically it forms **two complementary frequency bands with contact audio** — **tactile skin and joint torque own 0–50 Hz static grip force, shear, pressure maps, and compliance** (where microphones are completely blind, since steady force makes no sound), while **contact audio owns 50 Hz–20 kHz micro-vibration and transients** (incipient slip, snap-fit clicks, fractures — far faster than 30–60 Hz optical tactile pads, yet trivially captured by a cheap piezo mic). Wired directly into the local 50–1000 Hz reflex loop without touching the cloud, they enable 20 ms slip-recovery and collision-yield reflexes (and in the near term, while fingertip skins solve durability and wiring, joint torque + piezo contact mics serve as a remarkably pragmatic bridge).

**Third, making the Silence / Speak / Escalate Gate an always-on first-class primitive.**
By default, the on-device full-duplex core sits in ultra-low-power silent observation — keeping neither speech nor the cloud slow brain active over 90% of the time, while maintaining a sharp local window via ultra-low-bitrate, semantically factorized streaming tokens (the representation thread we have been exploring in ALMTokenizer[^almtokenizer] and UniAudio 2.0[^uniaudio2]). Only when danger looms, a proactive cue adds value, or a user gazes and speaks does the gate ramp capture rate and open the channel.

**Fourth, a Unified Preemption Bus where interrupting speech equals smoothly replanning motion.**
Early monolithic attempts like ELLSA[^ellsa] (ICLR 2026) packed everything into one SA-MoE, resulting in speaking-while-acting distraction drops on LIBERO and reducing barge-in to emitting a discrete `"Action Cancelled"` token. In next-generation physical full-duplex, speech and actuation share a **5–80 ms on-device preemption bus**: when a person shouts "stop!" or "gentler!", the fast core cuts or pivots speech and injects a smooth deceleration / force-yield boundary straight into the RTC motor stream within 50 ms — zero round-trip to System 2 required.

---

## 4. What should Physical AI actually look like? {#sec-4}

Put Sections 2 and 3 together, and a concrete picture of **how Physical AI should be built** emerges.

It will neither be one flat monolithic Transformer regressing 200 Hz torques directly from raw video and waveforms (which breaks under the thinking-time vs. physical-time conflict and cross-rate gradient interference), nor will it stay stuck at today's stopgap of gluing two unrelated frozen models with a one-way linear adapter.

Why is today's frozen bridging (Skydive Duo[^skydive-duo] / Skydive-Neo[^skydive-neo]) only a transitional stage? Because of the **Data Processing Inequality**:

$$I\!\left(X;\,\mathrm{Bridge}(Z)\right) \le I(X;\,Z)$$

A thin one-way bridge can only pass information already preserved inside the frozen representation $$Z$$. If the frozen slow backbone threw away 20 ms incipient-slip acoustics or subtle vocal hesitation as "noise" during semantic pretraining — and the frozen motor policy trained in silence left no latent degrees of freedom for acoustic modulation — no low-rank projection can resurrect erased mutual information.

**Mature Physical AI looks like an organic dual-speed system co-trained around a bidirectional physical-semantic interface:**

![Physical AI: Native Omni Reasoning × Real-Time Full-Duplex](/img/blog/physical-full-duplex/fig4_physical_architecture.svg)

**caption**: "Blueprint for Physical AI: a Next-Gen Astra 4D native omni world model coupled with a Next-Gen Physical Full-Duplex on-device core through a bidirectional physical-semantic interface and surprise-driven escalation."

Three tightly coupled layers make it work:

1. **Cloud / High-Compute: Next-Gen Native Omni World Model (0.2–5 Hz, variable test-time compute)**
   Owns 4D physical understanding, persistent event memory, internal world-model rollouts, tool/code use, and complex planning. It must hear spatial/contact acoustics and see continuous 3D video natively — never through an ASR text bottleneck.
2. **On-Device Body / Glasses: Next-Gen Physical Full-Duplex Core (10–200 Hz, hard real-time)**
   Owns multi-mic spatial grounding and privacy filtering, ultra-compact streaming representations, silence/escalation gating, unified Flow-Matching + RTC speech and motor control, and independent 5–80 ms safety preemption.
3. **The Real Glue: Co-Designed Bidirectional Interface + Surprise-Driven Escalation**
   Rather than bolting two strangers together after the fact, both sides are co-aligned around a shared physical-semantic bottleneck:
   - **Top-down (Slow Brain → Fast Body)**: sends structured **4D latent subgoals, force/caution priors** ("glass full of hot water — low slip margin"), dialogue intent, and attentional focus — not vague text prompts;
   - **Bottom-up (Fast Body → Slow Brain)**: during the 95% of routine execution where reality matches prediction, the slow brain stays asleep while compressed event summaries flow to memory. The moment the fast body detects **physical surprise (prediction error)** — an expected latch click never arrives, an anomalous slip frequency appears, or a human's voice suddenly hesitates — it escalates a high-fidelity audio-visual-tactile slice to wake up the slow brain for replanning.

This architecture also unlocks the **three-tier data flywheel** needed to break the web-video wall:
- **Tier 1 (Internet + human egocentric 4D audio-visual video)** teaches Next-Gen Astra general 4D physics, acoustic-visual causality, and embodiment-agnostic latent actions;
- **Tier 2 (High-fidelity acoustic-physics simulation)** generates the counterfactuals missing from the web — synthetic slip/contact sounds, wireless packet drops, safety emergencies, and "stay silent 95% of the time" reward data;
- **Tier 3 (Deployed surprise-triggered real-world loop)** turns every deployed wearable and robot into a selective data filter: instead of uploading 24 hours of dull footage, devices stream back only the few seconds around **physical surprise, human barge-in, and safety preemption**, continuously sharpening both the world model and the fast reflex core.

---

Looking back, GPT-6.3 Astra and Skydive in late 2026 showed that screen-based multimodal AI has largely found its working template. Moving into the physical world, the real challenge is reconnecting **deep world understanding** with **safe real-time action** inside one coherent system: native omni foundation models set how deeply an agent can understand and plan, while real-time full-duplex embodied systems determine how smoothly and safely it operates in physical time. Neither can substitute for the other — and both will likely evolve into forms quite different from what we have on screens today.

---

These are my working notes and architectural guesses at the end of 2026 — plenty of parts are speculative, especially on embodied dynamics and world-model interfaces where I am still learning. Glad to debate, push back, or compare ideas on X [@dcyang98](https://x.com/dcyang98), by email at [dcyang@se.cuhk.edu.hk](mailto:dcyang@se.cuhk.edu.hk), or on GitHub [@yangdongchao](https://github.com/yangdongchao).

---

### References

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
