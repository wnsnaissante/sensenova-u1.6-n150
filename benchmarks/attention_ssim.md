# Generation attention SSIM on Wormhole n150s

Each score compares the final RGB image with the **BFP8 FlashAttention**
output using `torch.cat` for prefix KV, with the same prompt and seed.
The original BF16 checkpoint was not evaluated. SSIM measures similarity
to this reference and cannot establish which backend has better visual quality.

| Scene | Seed | Fused KV + Flash | Fused KV + TT-NN |
|---|---:|---:|---:|
| Robot poster | 42 | 1.000000 | 0.871705 |
| Fishing village | 123 | 1.000000 | 0.981922 |
| Red panda | 7 | 1.000000 | 0.979484 |

## Reproduction

Run `scripts/profile_e2e.py` with the 42-layer SenseNova-U1.6-8B-MoT
checkpoint merged with the 8-step v1.0 LoRA at scale 1.0. Use Kohaku-TT
`effc9a9`, `tt:0`, BFP8, 1024×1024, 8 Euler steps, CFG 1 and shift 3.
Leave `KTT_SDPA_FP32_DEST` unset. Check the generation SDPA counters in
the profile to confirm which kernel ran.

| Generation path | Introduced in | `KTT_FUSED_KV` | `KTT_GEN_SDPA` |
|---|---|---|---|
| Reference with fused QKV and `torch.cat` | `4d07462` | `0` | `auto` |
| Fused KV + Flash | `a6424eb` | `1` | `auto` |
| Fused KV + TT-NN | `422a0b6` | `1` | `ttnn` |

Use the following prompts in table order.

1. A clean poster titled Hello Wormhole with a minimalist robot
2. A rainy evening in a small fishing village, red and blue boats moored below steep stone steps, warm lights reflected in the harbor, realistic photograph.
3. A red panda sitting on a mossy branch, detailed fur, warm morning light filtering through green bamboo, wildlife photography

Decode the PNGs as 8-bit RGB tensors in CHW order. Compute
`sensenova_u16.metrics.image_parity_metrics(candidate, reference, data_range=255)["ssim"]`
using the 7×7 Gaussian window and round to six decimal places.
