<div align="center">

# Nemotron-VLA

**Vision-Language-Action Model powered by NVIDIA Foundation Models**

*NVIDIA RADIO · NVIDIA Nemotron Nano 9B v2 · Diffusion Policy*

<!-- Coming soon: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](#) -->

<img src="assets/demo.gif" width="50%">

</div>

---

## 실습 (Google Colab)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JJoonII/nemotron-vla-tutorial/blob/main/nemotron_vla_lab_colab.ipynb)

1. 위 배지를 눌러 Colab에서 `nemotron_vla_lab_colab.ipynb`를 엽니다.
2. `런타임 → 런타임 유형 변경 → GPU`(T4 무료로 충분)를 고릅니다.
3. `런타임 → 모두 실행`. 코드와 데이터는 노트북이 알아서 받습니다.

| 구성 | 내용 |
|---|---|
| 본 실습 (0–6단계) | 데이터 1.1GB → RADIO 특징 → 정책 학습 → 시뮬레이터 평가 → 미리 준비된 명령문 실험 · 처음 보는 태스크에 시켜 보기. 9B 언어 모델은 내려받지 않음 |
| 부록 A (선택) | 새 명령문을 Nemotron으로 직접 인코딩. 첫 실행 시 17.8GB 다운로드 |
| 부록 B (선택) | 다른 태스크 조합(예: 서랍·창문·수도꼭지·문 열기/닫기 짝)으로 다시 학습 |
| `nemotron_text_embeddings.npz` | 미리 계산한 Nemotron 임베딩 82개 (본 실습용) |

원본 노트북 `nemotron_vla.ipynb`, `nemotron_vla_minimal.ipynb`는 참고용입니다. Colab에서 그대로 실행하면 설치 누락, 없는 파일 참조, mamba-ssm 빌드, RAM 부족(69–85GB) 때문에 끝까지 실행되지 않습니다.

이 저장소는 [keivalya/nemotron-vla](https://github.com/keivalya/nemotron-vla)(MIT)의 fork입니다.

---

## Overview

Nemotron-VLA is a fully-functional Vision-Language-Action model that uses NVIDIA's foundation models as its backbone. It demonstrates how to build a VLA that takes camera images + text instructions → robot actions, using state-of-the-art NVIDIA models for vision and language understanding.

### Architecture

       [Camera Image]               [Text Instruction]              [Robot State]
             │                              │                             │
             ▼                              ▼                             ▼
    ┌──────────────────┐           ┌──────────────────┐          ┌──────────────────┐
    │   NVIDIA RADIO   │           │  Nemotron Nano   │          │  State Encoder   │
    │  (Vision ViT)    │           │   (Text LLM)     │          │      (MLP)       │
    └────────┬─────────┘           └────────┬─────────┘          └────────┬─────────┘
             │ (Frozen)                     │ (Frozen)                    │ (Trainable)
             │                              │                             │
             ▼                              ▼                             ▼
      ┌────────────┐                 ┌────────────┐                     │
      │ Vision Proj│                 │ Text Proj  │                     │
      └──────┬─────┘                 └──────┬─────┘                     │
             │                              │                             │
             └──────────────┬───────────────┘                             │
                            │                                             │
                            ▼                                             ▼
                  ┌────────────────────┐                        ┌────────────┐
                  │   Cross-Attention  │◄───────────────────────┤ LayerNorm  │
                  │       Fusion       │                        └────────────┘
                  └─────────┬──────────┘
                            │ (Fused Context)
                            ▼
                  ┌────────────────────┐
                  │  Diffusion Policy  │
                  │       Head         │
                  └─────────┬──────────┘
                            │
                            ▼
                     [Robot Action]

### Models Used

| Modality | Model | Source | Trainable? |
|----------|-------|--------|------------|
| Vision | **NVIDIA RADIO** | [HuggingFace](https://huggingface.co/nvidia/RADIO) | Frozen |
| Language | **NVIDIA Nemotron Nano 9B v2** | [HuggingFace](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2) | Frozen |
| Fusion | Cross-Attention Module | Custom | **Trained** |
| Action | Diffusion Policy Head | Custom | **Trained** |

## Getting Started

### Option 1: Google Colab (Recommended)

1. Upload `nemotron_vla.ipynb` to Google Colab
2. Set runtime to **GPU → A100** (Colab Pro required)
3. Run all cells sequentially

The notebook will:
- Install all dependencies
- Write helper modules (`env.py`, `models.py`, `utils.py`)
- Collect expert demonstrations from MetaWorld
- Precompute embeddings from NVIDIA models
- Train the VLA
- Evaluate and save videos

### Option 2: Local Setup

```bash
# Clone and setup
git clone <repo-url>
cd nemotron-vla

# Install dependencies
pip install torch torchvision transformers accelerate
pip install gymnasium metaworld mujoco
pip install causal-conv1d mamba-ssm
pip install imageio[ffmpeg] matplotlib
```

## Project Structure

```
nemotron-vla/
├── nemotron_vla.ipynb    # Main Colab notebook (run this!)
├── env.py                # MetaWorld environment wrapper
├── models.py             # All model components
│   ├── RADIO loading     #   NVIDIA RADIO vision encoder
│   ├── Nemotron loading  #   Nemotron Nano 9B text encoder
│   ├── StateEncoder      #   Robot state MLP
│   ├── CrossAttentionFusion  # Multi-modal fusion
│   ├── DiffusionPolicyHead   # DDPM action generation
│   └── NemotronVLA       #   Full VLA model
├── utils.py              # Dataset, training, evaluation
└── README.md             # This file
```

## Memory Management Strategy

The key insight enabling training on A100 40GB:

1. **Load RADIO** → extract vision features for all images → **unload** (~1.4GB freed)
2. **Load Nemotron 9B** → extract text embedding → **unload** (~18GB freed)
3. **Train** only lightweight fusion + diffusion (~0.8M params, <4GB)

## Key Differences from mini-VLA

| Feature | mini-VLA | Nemotron-VLA |
|---------|----------|--------------|
| Vision | TinyCNN (random init) | NVIDIA RADIO (pretrained) |
| Language | GRU + SimpleTokenizer | Nemotron Nano 9B v2 |
| Fusion | MLP concatenation | Cross-attention |
| Action Head | 2-layer MLP denoiser | 3-layer with LayerNorm |
| Training | End-to-end | Precompute + train head |

## License

This project uses NVIDIA models under their respective licenses:
- NVIDIA RADIO: [License](https://huggingface.co/nvidia/RADIO)
- NVIDIA Nemotron: [NVIDIA Open Model License](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2)
