# Motion preprocessing on MVCAP-Bench

We evaluated four classical video-processing methods and one learned optical-flow method (RAFT) on the original MVCAP-Bench challenges. For each method, a vision-language model received the processed visual input and answered the original six-choice question. Each level contains 200 challenges. The score is the percentage answered correctly on the first attempt (Pass@1). Random guessing gives 16.7%.

![Pass@1 for each level, method and model. All values appear in the following table.](motion-preprocessing.png)

## Offline six-choice results

Each cell gives **L1 / L2 / L3** Pass@1 in percent. The first row shows performance on the original challenges. The final row shows the paired foreground-only control, which preserves the targets and choices while removing the dynamic background.

| Input | GPT-5-mini | Gemini-3-Flash | Claude-Sonnet-4.6 | Doubao-Seed-2.0-Pro | Qwen3.5-Plus |
| --- | --- | --- | --- | --- | --- |
| Original MVCAP-Bench | 12.0 / 16.0 / 23.0 | 21.5 / 24.5 / 16.7 | 16.7 / 21.5 / 19.0 | 18.0 / 17.0 / 19.7 | 18.2 / 19.1 / 19.7 |
| Temporal projection | 42.0 / 28.0 / 14.5 | 97.0 / 27.5 / 9.0 | 17.0 / 17.5 / 15.5 | 19.5 / 19.5 / 15.5 | 28.5 / 21.0 / 17.0 |
| Frame differencing | 37.5 / 29.5 / 15.5 | 95.5 / 32.5 / 9.5 | 21.0 / 14.5 / 14.5 | 21.5 / 20.5 / 13.0 | 28.0 / 21.0 / 21.0 |
| Farnebäck motion boundaries | 100.0 / 29.0 / 12.0 | 99.0 / 26.5 / 9.5 | 99.0 / 21.5 / 18.0 | 99.5 / 37.5 / 16.5 | 99.5 / 29.0 / 19.0 |
| Motion segmentation | 94.5 / 27.0 / 16.0 | 99.0 / 25.0 / 10.5 | 98.0 / 23.0 / 15.0 | 100.0 / 36.0 / 16.5 | 100.0 / 29.5 / 18.0 |
| RAFT optical flow (learned) | 22.0 / 31.0 / 9.0 | 63.5 / 22.0 / 3.0 | 43.5 / 21.0 / 16.5 | 32.5 / 38.5 / 13.0 | 66.5 / 33.5 / 17.0 |
| MVCAP-Bench-FG | 94.5 / 71.5 / 22.0 | 100.0 / 78.5 / 30.5 | 100.0 / 75.0 / 31.0 | 100.0 / 59.6 / 26.0 | 100.0 / 62.8 / 33.2 |

With Farnebäck motion boundaries, GPT-5-mini selected the correct four-character string on all 200 L1 challenges. The same setting yielded 29.0% on L2 (58/200) and 12.0% on L3 (24/200). L2 requires recognizing a rotating 3D object from its motion-defined structure. L3 requires identifying a human action from point-light biological motion. Across the five tested preprocessing methods and five models, the highest scores were 38.5% on L2 and 21.0% on L3.

[Paper](https://arxiv.org/abs/2609.27461) · [Offline benchmark and annotations](https://github.com/zeyu1998/MVCAP/releases/tag/bench-v1.0)
