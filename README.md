# SenseNova-U1.6-8B-MoT on Wormhole n150s

Tenstorrent Wormhole n150s 한 장에서 SenseNova-U1.6-8B-MoT를 실행하는 PyTorch 추론 패키지입니다. Kohaku-TT가 PyTorch 연산을 장치에 전달하고, 모델의 반복 연산은 Wormhole용 융합 커널로 처리합니다.

[성능 비교](#성능-비교) · [실행 방법](#실행-방법) · [벤치마크 재현](#벤치마크-재현) · [최적화 이력](#최적화-이력) · [테스트](#테스트)

## 성능 비교

**기본 설정의 웜 스텝은 484.16 ms로, TT-NN 커널 기준선보다 2.62배, 모델 융합을 끈 Kohaku-TT보다 2.31배 빠릅니다.** 이미지 한 장의 전체 생성 시간은 TT-NN 기준 42.05초에서 33.05초로 약 9초 줄었습니다.

> **TT-NN 기준선의 범위** · 여섯 경로 모두 같은 PyTorch 모델과 Kohaku-TT 프런트엔드를 사용합니다. TT-NN 기준선에서는 모델 융합과 Kohaku-TT 자체 프로그램을 모두 끄고 두 단계의 자체 프로그램 실행 횟수가 0임을 확인했습니다. 독립적으로 작성하고 튜닝한 TT-NN Python 모델의 성능은 측정하지 않았습니다.

### 1024×1024 이미지 한 장 생성

42레이어 전체, BFP8, 사전 병합 8-step LoRA, Euler 8스텝, CFG 1, shift 3, seed 42를 사용했습니다. 캐시 준비 후 설정별로 별도 프로세스를 한 번씩 실행했습니다. 배수는 각 기준선의 웜 스텝 시간을 해당 행의 웜 스텝 시간으로 나눈 값입니다. [스텝별 시간과 커널 카운터](benchmarks/wormhole_n150s.json)를 함께 제공합니다.

| 실행 경로 | 웜 ms/step | TT-NN 대비 | Kohaku-TT 대비 | 8스텝 합계 | E2E | SSIM |
|---|---:|---:|---:|---:|---:|---:|
| TT-NN 커널 기준선 | 1,268.14 | 1.00× | 0.88× | 14.17초 | 42.05초 | 0.777523 |
| TT-NN + Kohaku-TT RGB | 1,113.14 | 1.14× | 1.00× | 12.84초 | 39.12초 | 0.753145 |
| Kohaku-TT 기본 연산 | 1,116.64 | 1.14× | 1.00× | 11.76초 | 38.35초 | 0.934811 |
| **모델 융합 + Flash (기본)** | **484.16** | **2.62×** | **2.31×** | **6.16초** | **33.05초** | **1.000000** |
| 모델 융합 + TT-NN SDPA | 472.62 | 2.68× | 2.36× | 6.08초 | 33.50초 | 0.871705 |
| 융합 + Flash, KV는 `torch.cat` | 491.08 | 2.58× | 2.27× | 6.28초 | 32.96초 | 1.000000 |

**SSIM의 기준 이미지**는 마지막 행의 BFP8 FlashAttention + `torch.cat` 출력입니다. 원본 BF16과의 비교는 수행하지 않았습니다. SSIM은 같은 프롬프트와 시드에서 기준 이미지와의 유사도를 나타냅니다. 낮은 값만으로 어느 쪽의 화질이 더 좋은지 판단할 수 없습니다.

- **기본 경로**는 TT-NN 대비 웜 스텝 시간을 61.8% 줄였습니다. 8스텝 denoise는 2.30배, 로딩과 PNG 저장을 포함한 E2E는 1.27배 빨라졌습니다.
- **생성 SDPA만 TT-NN으로 전환**하면 기본 경로보다 웜 스텝이 11.54 ms 짧았습니다. 이번 실행의 E2E는 0.45초 더 걸렸습니다. 로딩과 첫 스텝의 변동을 고려하면 한 장 전체의 가속을 단정하기 어렵습니다.
- **기본 경로의 prefix KV 융합**은 `torch.cat` 대비 스텝당 6.92 ms를 줄였습니다. [세 프롬프트의 SSIM 기록](benchmarks/attention_ssim.md)에서 모두 1.000000을 유지했습니다.

### 단계별 비용과 실제 커널 실행 횟수

기본 경로에서 두 브랜치의 로딩과 BFP8 패킹은 **22.70초로 E2E의 68.7%**를 차지했습니다. 모든 경로에서 CPU 폴백은 0회였습니다. 시간 단위는 초이며 마지막 열은 Kohaku-TT의 자체 프로그램 실행 횟수입니다.

| 설정 | 1단계 로딩 | Prefix prefill | 2단계 로딩 | 첫 스텝 | 자체 프로그램 1단계 / 2단계 |
|---|---:|---:|---:|---:|---:|
| `ttnn` | 10.47 | 3.96 | 10.61 | 5.29 | 0 / 0 |
| `ttnn_rgb` | 11.00 | 1.75 | 10.81 | 5.05 | 0 / 54 |
| `kohaku` | 10.35 | 1.63 | 10.70 | 3.94 | 1,182 / 15,903 |
| `fused` | 11.21 | 1.47 | 11.49 | 2.77 | 504 / 3,894 |
| `fused_ttnn` | 11.27 | 1.85 | 11.56 | 2.77 | 504 / 3,516 |
| `cat_flash` | 11.11 | 1.40 | 11.42 | 2.84 | 504 / 3,516 |

### 모듈별 시간

마지막 스텝을 한 번 더 실행하면서 모듈 경계마다 장치를 동기화했습니다. 계측 오버헤드 때문에 합계가 위의 웜 평균과 다릅니다. 단위는 ms입니다.

| 모듈 | TT-NN | TT-NN + RGB | Kohaku-TT | 융합 + Flash | 융합 + TT-NN SDPA |
|---|---:|---:|---:|---:|---:|
| Attention | 647.49 | 639.70 | 685.97 | 161.92 | 147.20 |
| MLP | 250.35 | 236.62 | 245.74 | 235.43 | 226.09 |
| Norms 및 잔차 연산 | 143.83 | 134.55 | 145.55 | 48.40 | 42.89 |
| VisionStem | 82.53 | 82.22 | 46.62 | 46.60 | 46.60 |
| RGBHead | 177.11 | 21.71 | 21.92 | 20.93 | 20.87 |
| Embedders | 1.96 | 1.91 | 1.61 | 1.54 | 1.50 |
| 기타 | 10.66 | 9.03 | 13.22 | 10.34 | 9.20 |
| **계측 합계** | **1,313.94** | **1,125.75** | **1,160.63** | **525.16** | **494.35** |

TT-NN에서 RGB 헤드의 자체 커널만 허용해도 RGB 복원이 177.11 ms에서 21.71 ms로 줄었습니다. Kohaku-TT 기본 연산에 모델 융합을 추가했을 때 가장 큰 차이는 Attention에서 나왔습니다. 685.97 ms에서 161.92 ms로 줄어 기본 경로에서는 MLP가 44.8%로 가장 큰 비중을 차지합니다.

## 실행 방법

### 사전 병합 체크포인트가 있는 경우

저장소 루트에서 실행합니다. 8-step LoRA를 병합한 모델에는 `--steps 8 --cfg 1`을 명시합니다. CLI의 기본값은 Base 모델에 맞춘 50스텝과 CFG 4입니다.

```bash
MERGED=checkpoints/sensenova-u1.6-8b-mot-8step
.venv/bin/sensenova-u16 generate \
  --model "$MERGED" --device tt:0 --quant bfp8 \
  --prompt "A clean poster titled Hello Wormhole with a minimalist robot" \
  --height 1024 --width 1024 --steps 8 --cfg 1 --shift 3 --seed 42 \
  --output outputs/robot.png
```

### 환경 준비

| 항목 | 측정 환경 |
|---|---|
| 카드 | Wormhole n150s 1장, 8×8 코어, 가용 DRAM 11.72 GiB |
| 호스트 | RAM 46 GiB, Python 3.13.11, uv |
| PyTorch 백엔드 | `torch==2.15.0+cpu`, 커스텀 `kohakutt==0.1.1` (`effc9a9`, editable) |
| TT-Metal / TT-NN | 로컬 빌드 `v0.81.1-dirty` (`d80d9482`, 로컬 변경 포함) |
| 모델 도구 | `transformers==5.27.0`, `safetensors==0.8.0` |

[pyproject.toml](pyproject.toml)의 `tool.uv.sources`는 `/home/wnsdud/Kohaku-TT`를 가리킵니다. Wormhole B0 FlashAttention과 커널 DSL이 포함된 해당 포크, 드라이버, TT-Metal 빌드가 필요합니다. 경로가 다르면 해당 항목을 수정하고 `uv sync --python 3.13`으로 잠금 파일을 갱신합니다.

```bash
export TT_METAL_HOME="$HOME/tt-metal"
export TT_METAL_RUNTIME_ROOT="$TT_METAL_HOME"
uv sync --locked --python 3.13
.venv/bin/ktt doctor
```

Kohaku-TT를 처음 빌드하는 경우 포크의 `docs/install.md`에 따라 같은 PyTorch와 TT-Metal을 대상으로 `src/kohakutt_native/_ktt_native.so`를 빌드한 뒤 `ktt doctor`를 실행합니다. PyTorch CPU 휠을 사용해도 Kohaku-TT가 `tt:0` 장치를 등록합니다.

### Base 모델과 8-step LoRA 준비

아래 명령은 측정에 사용한 리비전을 지정합니다. Base는 약 35.1 GB로 8개 샤드에 나뉘며, 어댑터는 약 815 MB입니다. 병합본을 만들 때 약 35 GB가 추가로 필요합니다.

```bash
BASE=$(.venv/bin/hf download --quiet sensenova/SenseNova-U1.6-8B-MoT \
  --revision e90ed88a9645ce5a416f70c1322103db70377dfe \
  --include '*.safetensors' --include '*.json' --include 'merges.txt')
LORA=$(.venv/bin/hf download --quiet sensenova/SenseNova-U1.6-8B-MoT-LoRAs \
  SenseNova-U1.6-8B-MoT-LoRA-8step-v1.0.safetensors \
  --revision 2b75cdcdc11f7dc5f78058c47c3725ccebe77936)
MERGED=checkpoints/sensenova-u1.6-8b-mot-8step
.venv/bin/python scripts/merge_lora.py \
  --model "$BASE" --lora "$LORA" --scale 1 --output "$MERGED"
```

출력 폴더는 새 경로 또는 빈 폴더여야 합니다. 측정본의 `lora_merge_info.json`에는 대상 294개 일치, 누락 0개가 기록됐습니다. 기본 설정은 변경하지 않은 파일을 원본에 심볼릭 링크로 연결합니다. 독립 복사본이 필요하면 `--copy-unmodified`를 붙입니다.

| 사용 목적 | `generate`에 전달할 옵션 |
|---|---|
| Base 50스텝 | `--model "$BASE" --steps 50 --cfg 4` |
| 실행 중 LoRA 병합 | `--model "$BASE" --lora "$LORA" --lora-scale 1 --steps 8 --cfg 1` |
| 사전 병합 8스텝 | `--model "$MERGED" --steps 8 --cfg 1` |

사전 병합본에는 LoRA를 다시 적용하지 마세요. CFG가 1이면 스텝당 denoiser를 한 번 호출하고, 그 외에는 조건부와 무조건부를 각각 한 번 호출합니다.

### 한 장에서 두 브랜치를 번갈아 실행하는 방법

Qwen3 기반 NEOChatModel은 42개 레이어, hidden 4,096, FFN 12,288, Q/KV 헤드 32/8, head dimension 128을 사용합니다. 가중치 키는 1,116개입니다. 두 브랜치의 BFP8 가중치 합계가 약 16.2 GiB여서 [로더](src/sensenova_u16/weights/loader.py)가 한 번에 한 브랜치만 레이어 단위로 읽고 패킹합니다.

| 단계 | 장치에 올리는 대상 | 다음 단계로 전달하는 값 |
|---|---|---|
| 1. Understanding | 토큰 임베딩은 CPU에서 처리하고 LM head를 생략한 채 프롬프트를 prefill | 레이어별 prefix K/V를 CPU BF16으로 복사한 뒤 브랜치 해제 |
| 2. Generation | `_mot_gen` 가중치와 prefix K/V | Euler 스텝마다 prefix를 재사용하고 최종 RGB 이미지를 PNG로 저장 |

단계별 장치 사용량은 약 8.1–8.3 GiB로 3.4–3.6 GiB가 남습니다. 예제 프롬프트의 prefix는 262토큰, 42개 레이어의 KV 합계는 42.98 MiB입니다.

### 기타 CLI 기능

| 명령 | 용도 | 주요 옵션 |
|---|---|---|
| `generate` | 텍스트로 이미지 생성, 참조 이미지 편집 | `--ref-image PATH` 반복 가능 |
| `understand` | 이미지 또는 텍스트 기반 질의응답 | `--image PATH`, `--max-new-tokens 256` |
| `self-correct` | 생성 결과 검토 후 수정, 승인 시 조기 종료 | `--max-passes 5`, `--output-dir DIR` |

전체 42레이어에서 검증한 범위는 텍스트 기반 이미지 생성입니다. 참조 이미지 편집, VLM 질의응답, 자가 교정은 전체 체크포인트로 검증이 남아 있습니다.

## 벤치마크 재현

[비교 스크립트](scripts/benchmark_backends.py)는 각 설정을 별도 프로세스로 순서대로 실행합니다. 새 환경에서는 TT-Metal 커널을 처음 컴파일하는 비용이 큽니다. 아래 첫 실행으로 캐시를 준비하고 두 번째 실행의 결과를 비교합니다.

```bash
.venv/bin/python scripts/benchmark_backends.py --model "$MERGED" --output-dir outputs/warmup
.venv/bin/python scripts/benchmark_backends.py --model "$MERGED" --output-dir outputs/backends
.venv/bin/python scripts/benchmark_backends.py --output-dir outputs/backends --summarize-only
```

각 폴더에는 설정별 PNG와 [프로파일러](scripts/profile_e2e.py)의 JSON이 저장됩니다. 마지막 명령은 기존 파일로 시간과 SSIM을 다시 계산합니다. 측정 조건을 바꾸려면 `scripts/profile_e2e.py`를 직접 실행합니다.

| 결과 파일 이름 | Kohaku-TT 설정 | 모델 융합 | Prefill → 생성 SDPA |
|---|---|---|---|
| `ttnn` | 자체 커널 전체 끔 | 전체 끔 | TT-NN → TT-NN |
| `ttnn_rgb` | RGB 헤드의 합성곱과 픽셀 셔플만 허용 | 전체 끔 | TT-NN → TT-NN |
| `kohaku` | 백엔드 기본값 | 전체 끔 | Flash → Flash |
| `fused` | 백엔드 기본값 | 전체 켬 | Flash → Flash |
| `fused_ttnn` | `KTT_GEN_SDPA=ttnn` | 전체 켬 | Flash → TT-NN |
| `cat_flash` | 백엔드 기본값 | prefix KV만 `torch.cat` 사용 | Flash → Flash |

`ttnn`은 모델 융합을 모두 끄고 `KTT_CUSTOM_KERNELS=0`, `KTT_GEMM=0`, `KTT_OWN_ATTENTION=0`, `KTT_OWN_CONV=0`, `KTT_OWN_UPSAMPLE=0`, `KTT_CONV_COLUMNS=0`을 적용합니다. 마지막 세 옵션을 생략하면 RGB 헤드에서 자체 프로그램이 54회 실행됩니다. TT-NN 경로의 픽셀 셔플은 여러 행렬곱과 덧셈으로 분해되므로, 헤드 구현이 전체 배수에 미치는 영향을 `ttnn_rgb`에서 따로 확인할 수 있습니다.

- **웜 스텝**은 장치 동기화 후 기록한 스텝 1–7의 산술평균입니다. 8스텝 합계에는 초기화 비용이 드는 스텝 0도 포함됩니다.
- **E2E**는 체크포인트 경로 확인부터 장치 종료까지입니다. 두 브랜치 로딩, prefill, denoise, PNG 저장을 포함합니다. 마지막 스텝을 모듈별로 다시 측정한 시간은 `e2e_excluding_breakdown_ms`에서 제외합니다.
- **경로 검증**은 prefill 42회와 생성 378회(42레이어 × 8스텝 + 계측용 42회)의 SDPA 카운터를 사용합니다. 스크립트는 TT-NN 기준선의 두 단계에서 자체 프로그램이 실행되거나 어느 설정에서든 CPU 폴백이 발생하면 비교를 중단합니다. 토큰 임베딩과 같은 명시적 CPU 작업은 폴백에 포함되지 않습니다.

이 빌드에서 TT-NN 합성곱의 첫 메모리 배치 시도 중 `DRAM Auto slice could not find valid slice configuration` 로그가 발생했습니다. Kohaku-TT는 TT-NN 자동 배치로 재시도했습니다. 프로세스 종료 상태, 결과 JSON과 폴백 카운터까지 확인합니다.

## 최적화 이력

아래는 각 변경을 도입할 당시의 **별도 측정**입니다. 모두 사전 병합한 8-step 모델과 동일한 로봇 포스터 프롬프트를 사용했습니다. 누적 배수의 기준은 초기 Kohaku-TT 구현입니다. 실행 중 LoRA를 병합한 초기 기록은 1,119.91 ms/step이었고, 아래 표는 사전 병합 조건을 맞춘 1,117.98 ms/step을 기준으로 삼았습니다.

| 커밋 | 누적 변경 | 웜 ms/step | 초기 대비 | 해당 변경을 끄는 환경 변수 |
|---|---|---:|---:|---|
| `312230c` | 두 브랜치 스테이징과 레이어별 BFP8 패킹 | 1,117.98 | 1.00× | — |
| `716aab7` | [Q/K RMSNorm과 3D mRoPE 융합](src/sensenova_u16/model/fused_qk_rope.py) | 582.03 | 1.92× | `KTT_FUSED_QK_ROPE=0` |
| `0c8319e` | [Residual Add, RMSNorm, SwiGLU 융합](src/sensenova_u16/model/fused_ops.py) | 496.18 | 2.25× | `KTT_FUSED_NORM=0`, `KTT_FUSED_SWIGLU=0` |
| `4d07462` | [QKV 가중치를 호스트에서 결합 후 한 번에 투영](src/sensenova_u16/model/linear.py) | 489.29 | 2.28× | `KTT_FUSED_QKV=0` |
| `a6424eb` | [두 데이터 이동 프로세서로 prefix K/V 병렬 조립](src/sensenova_u16/model/fused_kv.py) | 484.07 | 2.31× | `KTT_FUSED_KV=0` |
| `422a0b6` | [생성 SDPA에 TT-NN 선택 가능](src/sensenova_u16/model/mot_blocks.py) | 472.11 | 2.37× | `KTT_GEN_SDPA=auto` |

마지막 행은 `KTT_GEN_SDPA=ttnn`을 명시한 실험입니다. 기본 경로에서는 Kohaku-TT가 SDPA 커널을 선택합니다. `KTT_FUSED_LINEAR=0`을 설정하면 QKV 결합도 비활성화됩니다.

## 테스트

```bash
.venv/bin/python -m pytest -q -m 'not hw'
KTT_HW=1 .venv/bin/python -m pytest -q
```

위 환경에서 CPU 80건과 Wormhole 하드웨어 15건, 총 95건이 통과했습니다. 두 번째 명령은 실장치 테스트를 포함합니다. 성능 측정과 테스트는 같은 카드에서 동시에 실행하지 마세요.

### 알려진 제약

- 전체 BFP4 양자화는 42개 레이어를 거치며 출력이 노이즈로 무너져 BFP8을 사용합니다.
- 이 환경에서 42개 레이어 전체를 `--compile`로 캡처하면 SIGSEGV가 발생했습니다. 실측은 모두 eager 모드입니다.
- VisionStem은 Conv2d 경로를 유지합니다. Wormhole에서 6차원 permute는 장치 멈춤을 유발했고, 4차원 pixel unshuffle은 기존 경로보다 느렸습니다.
