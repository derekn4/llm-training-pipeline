# DPO beta ablation

Policy initialized from the Phase 2 SFT checkpoint (`checkpoints/sft-r8-n5000/final`, LoRA r=8) merged into `Qwen/Qwen2.5-0.5B` and re-quantized to 4-bit NF4.
Preference data: `coseal/CodeUltraFeedback_binarized`, filtered to rating margin >= 2, 1000 train / 150 val pairs.
DPO adapters are LoRA r=16, lr 5e-5 cosine, 1 epoch, batch 1 x grad_accum 16, seed 42. Only `beta` varies.

| Run | beta | Train loss | Eval loss | Reward accuracy | Reward margin | Margin / beta | log(pi/pi_sft) | Peak VRAM (GB) | Wall clock (min) |
|---|---|---|---|---|---|---|---|---|---|
| dpo-beta0.1 | 0.1 | 0.5242 | 0.5567 | 0.6867 | 0.5938 | 5.9380 | 6.2103 | 1.17 | 19.8 |
| dpo-beta0.5 | 0.5 | 0.5106 | 0.6350 | 0.6933 | 0.7963 | 1.5926 | 2.3498 | 1.17 | 19.4 |

Reward accuracy is the fraction of held-out pairs where the policy assigns the chosen response a higher implicit reward than the rejected one. 0.5 is chance; anything near chance means DPO did not learn the preference, not that the preference was subtle.

Reward margin is beta * (log-ratio of chosen - log-ratio of rejected), so it is not comparable across beta values. Margin / beta divides beta back out: how far apart the policy pushed chosen and rejected, in nats, relative to the SFT reference.
