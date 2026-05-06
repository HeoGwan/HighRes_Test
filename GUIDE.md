# De-Aging + LivePortrait 통합 가이드

> **기준 OS: Windows 10/11**
> macOS / Linux 명령어는 각 단계 하단의 접기 메뉴에서 확인하세요.

## 목차
1. [프로젝트 개요](#1-프로젝트-개요)
2. [전체 파이프라인](#2-전체-파이프라인)
3. [사전 요구사항](#3-사전-요구사항)
4. [설치 방법](#4-설치-방법)
5. [디렉토리 구조](#5-디렉토리-구조)
6. [필요한 모델 파일](#6-필요한-모델-파일)
7. [사용 방법](#7-사용-방법)
8. [파라미터 설명](#8-파라미터-설명)
9. [문제 해결](#9-문제-해결)

---

## 1. 프로젝트 개요

이 프로젝트는 두 가지 모델을 통합합니다.

| 모델 | 역할 | 원본 레포 |
|------|------|-----------|
| **HighRes-Face-DeAging-SPADE** | 얼굴 사진에서 주름·모공·홍조를 줄여 디에이징 | [링크](https://github.com/imxuno/HighRes-Face-DeAging-SPADE) |
| **LivePortrait** | 정지 이미지를 드라이빙 영상의 동작에 따라 움직이게 생성 | [링크](https://github.com/KlingAIResearch/LivePortrait) |

**기존 방식의 문제점**: 미리 디에이징된 이미지가 있어야 LivePortrait 실행 가능
**개선된 방식**: 원본 얼굴 사진 하나만 입력하면 디에이징 → 애니메이션을 자동으로 수행

---

## 2. 전체 파이프라인

```
[입력] 현재 얼굴 사진 (JPG/PNG)
          ↓
[Step 1] BiSeNet으로 피부 영역 마스크 추출
          ↓
[Step 2] 주름 맵 (Laplacian+Gabor), 모공 맵 (DoG), 홍조 맵 (LAB a채널) 추출
          ↓
[Step 3] SPADE Generator로 디에이징 이미지 생성 → animations\{이름}_deaged.png 저장
          ↓
[Step 4] 디에이징 이미지를 소스로 LivePortrait 실행
          ↓
[출력] 디에이징된 얼굴이 드라이빙 영상처럼 움직이는 MP4 (animations\ 폴더)
```

---

## 3. 사전 요구사항

| 항목 | 요구 버전 / 조건 |
|------|-----------------|
| OS | Windows 10 / 11 (64비트) |
| Python | 3.10 이상 |
| CUDA | 11.8 이상 (NVIDIA GPU 권장) |
| FFmpeg | 시스템에 설치되어 PATH 등록 |
| Git | 최신 버전 |
| Anaconda 또는 Miniconda | 가상 환경 관리 |

> GPU 없이 CPU로도 실행 가능하지만 속도가 매우 느립니다.

---

## 4. 설치 방법

### 4.1 이 디렉토리에 LivePortrait 코드 받기

이 디렉토리에는 통합 모듈(`src\deaging\`, `inference_deaging.py`)이 이미 준비되어 있습니다.
LivePortrait 원본 코드를 이 디렉토리 안으로 가져옵니다.

명령 프롬프트(cmd) 또는 PowerShell을 **관리자 권한으로** 실행합니다.

```cmd
:: 현재 디렉토리로 이동
cd "C:\Users\사용자명\Desktop\YN"

:: LivePortrait를 임시 폴더에 클론
git clone https://github.com/KlingAIResearch/LivePortrait.git _lp_tmp

:: 파일을 현재 디렉토리로 복사 (숨김 파일 포함)
robocopy _lp_tmp . /E /XD .git

:: 임시 폴더 삭제
rmdir /s /q _lp_tmp
```

> `robocopy` 종료 코드가 1~7이면 정상입니다 (오류가 아님).

<details>
<summary>macOS / Linux</summary>

```bash
cd "/path/to/YN"

git clone https://github.com/KlingAIResearch/LivePortrait.git _lp_tmp
cp -r _lp_tmp/. .
rm -rf _lp_tmp
```

</details>

---

### 4.2 Conda 가상 환경 생성

Anaconda Prompt(또는 PowerShell with conda init)에서 실행합니다.

```cmd
conda create -n deaging-lp python=3.10 -y
conda activate deaging-lp
```

<details>
<summary>macOS / Linux</summary>

```bash
conda create -n deaging-lp python=3.10 -y
conda activate deaging-lp
```

</details>

---

### 4.3 PyTorch 설치

CUDA 버전을 먼저 확인합니다.

```cmd
nvidia-smi
```

출력된 `CUDA Version` 숫자에 맞게 설치합니다.

**CUDA 11.8:**
```cmd
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**CUDA 12.1:**
```cmd
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**CUDA 12.4 이상 / 최신:**
```cmd
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

설치 확인:
```cmd
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

> `True`가 출력되면 GPU 사용 가능 상태입니다.

<details>
<summary>macOS / Linux</summary>

```bash
# CUDA 버전 확인
nvidia-smi

# CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

</details>

---

### 4.4 의존성 설치

```cmd
:: LivePortrait 기본 의존성
pip install -r requirements.txt

:: 디에이징 추가 의존성
pip install kornia einops
```

> **선택사항**: 홍조 맵 품질 개선을 위해 opencv-contrib 설치
> ```cmd
> pip install opencv-contrib-python
> ```
> 설치하지 않아도 동작하며, bilateral filter로 자동 대체됩니다.

<details>
<summary>macOS / Linux</summary>

```bash
pip install -r requirements.txt
pip install kornia einops

# 선택사항
pip install opencv-contrib-python
```

</details>

---

### 4.5 FFmpeg 설치

FFmpeg는 영상 처리에 필수입니다.

**방법 A — winget (Windows 10/11 권장):**
```cmd
winget install Gyan.FFmpeg
```

**방법 B — 수동 설치:**
1. [https://ffmpeg.org/download.html](https://ffmpeg.org/download.html) 접속
2. `Windows builds from gyan.dev` 클릭 → `ffmpeg-release-essentials.zip` 다운로드
3. 압축 해제 후 폴더를 `C:\ffmpeg\` 에 배치
4. 시스템 환경 변수 `PATH`에 `C:\ffmpeg\bin` 추가

환경 변수 PATH 등록 방법:
- `Win + R` → `sysdm.cpl` 입력 → 고급 탭 → 환경 변수
- 시스템 변수 `Path` 선택 → 편집 → 새로 만들기 → `C:\ffmpeg\bin` 입력 → 확인

설치 확인 (새 cmd 창에서):
```cmd
ffmpeg -version
```

<details>
<summary>macOS / Linux</summary>

**macOS:**
```bash
brew install ffmpeg
```

**Ubuntu / Debian:**
```bash
sudo apt-get update && sudo apt-get install -y ffmpeg
```

**CentOS / RHEL:**
```bash
sudo dnf install ffmpeg
```

</details>

---

## 5. 디렉토리 구조

설치 완료 후 전체 디렉토리 구조:

```
YN\
├── inference.py                  # LivePortrait 원본 실행 스크립트
├── inference_deaging.py          # ★ 통합 실행 스크립트 (이 파일로 실행)
├── inference_animals.py          # LivePortrait 동물용 스크립트
├── app.py                        # Gradio UI
│
├── src\
│   ├── config\
│   │   ├── argument_config.py    # CLI 인자 정의
│   │   ├── inference_config.py   # 추론 설정
│   │   └── crop_config.py        # 얼굴 크롭 설정
│   │
│   ├── modules\                  # LivePortrait 핵심 모듈
│   │   ├── appearance_feature_extractor.py
│   │   ├── motion_extractor.py
│   │   ├── spade_generator.py
│   │   ├── warping_network.py
│   │   └── stitching_retargeting_network.py
│   │
│   ├── utils\                    # LivePortrait 유틸리티
│   │   ├── cropper.py
│   │   ├── io.py
│   │   ├── video.py
│   │   └── ...
│   │
│   ├── live_portrait_pipeline.py # LivePortrait 메인 파이프라인
│   ├── live_portrait_wrapper.py  # 모델 추론 래퍼
│   │
│   └── deaging\                  # ★ 디에이징 통합 모듈 (새로 추가됨)
│       ├── __init__.py
│       ├── networks.py           # SPADE Generator 아키텍처
│       ├── feature_extract.py    # 주름/모공/홍조 특징 추출
│       ├── bisenet.py            # BiSeNet 피부 세그멘테이션
│       └── deaging_pipeline.py   # 디에이징 파이프라인 래퍼
│
├── ckpts\                        # 모델 체크포인트
│   ├── appearance_feature_extractor.pth   # LivePortrait 체크포인트
│   ├── motion_extractor.pth
│   ├── spade_generator.pth
│   ├── warping_network.pth
│   ├── stitching_retargeting_network.pth
│   ├── insightface\              # 얼굴 탐지 모델
│   └── deaging\                  # ★ 디에이징 모델 (직접 배치 필요)
│       ├── spade_model.pth       # ← 학습된 SPADE 체크포인트
│       └── bisenet.pth           # ← BiSeNet 사전 학습 가중치
│
├── assets\
│   └── examples\
│       ├── source\               # 소스 이미지 예시
│       └── driving\              # 드라이빙 영상 예시
│
└── animations\                   # 결과물 출력 폴더 (자동 생성)
    ├── my_face_deaged.png        # 중간 결과: 디에이징된 정지 이미지
    └── my_face_deaged--d0.mp4    # 최종 결과: 디에이징+애니메이션 영상
```

---

## 6. 필요한 모델 파일

### 6.1 LivePortrait 공식 체크포인트

`ckpts\` 폴더에 LivePortrait 공식 체크포인트를 다운로드합니다.

```cmd
pip install huggingface_hub
huggingface-cli download KwaiVGI/LivePortrait --local-dir ckpts --exclude "*.git*" "README*"
```

> 속도가 느린 경우 [Hugging Face 페이지](https://huggingface.co/KwaiVGI/LivePortrait)에서 수동으로 내려받아 `ckpts\` 폴더에 배치하세요.

다운로드 후 필요한 파일 목록:

| 파일 | 위치 |
|------|------|
| `appearance_feature_extractor.pth` | `ckpts\` |
| `motion_extractor.pth` | `ckpts\` |
| `spade_generator.pth` | `ckpts\` |
| `warping_network.pth` | `ckpts\` |
| `stitching_retargeting_network.pth` | `ckpts\` |
| insightface 모델 | `ckpts\insightface\` |
| `landmark.onnx` | `ckpts\` |

<details>
<summary>macOS / Linux</summary>

```bash
pip install huggingface_hub
huggingface-cli download KwaiVGI/LivePortrait \
    --local-dir ckpts \
    --exclude "*.git*" "README*"
```

</details>

---

### 6.2 디에이징 모델 (직접 배치 필요)

`ckpts\deaging\` 폴더를 생성합니다.

```cmd
mkdir ckpts\deaging
```

<details>
<summary>macOS / Linux</summary>

```bash
mkdir -p ckpts/deaging
```

</details>

#### (A) SPADE 디에이징 체크포인트 — `ckpts\deaging\spade_model.pth`

HighRes-Face-DeAging-SPADE 레포에서 학습한 Generator 체크포인트입니다.
학습 완료 후 저장된 `.pth` 파일을 아래 경로로 복사하세요.

```cmd
copy "C:\path\to\HighRes-Face-DeAging-SPADE\checkpoints\netG_epoch_XX.pth" "ckpts\deaging\spade_model.pth"
```

> 체크포인트는 `SPADEGenerator(input_nc=3, label_nc=4, z_dim=256)` 구조로 학습된 것이어야 합니다.

<details>
<summary>macOS / Linux</summary>

```bash
cp /path/to/HighRes-Face-DeAging-SPADE/checkpoints/netG_epoch_XX.pth \
   ckpts/deaging/spade_model.pth
```

</details>

#### (B) BiSeNet 사전 학습 가중치 — `ckpts\deaging\bisenet.pth`

BiSeNet (face parsing 19-class) 공개 가중치를 다운로드합니다.

```cmd
pip install gdown
gdown "1jemBMiKonQ7rlSICRvpbE5W0wPrdl2lS" -O ckpts\deaging\bisenet.pth
```

위 명령이 실패하는 경우, 수동으로 다운로드합니다:
1. [Google Drive 링크](https://drive.google.com/file/d/154JgKpzCPW82qINcVieuPH3fZ2e0P812/view) 접속
2. 파일명 `79999_iter.pth` 다운로드
3. 파일을 `ckpts\deaging\bisenet.pth` 경로로 이동 및 이름 변경

<details>
<summary>macOS / Linux</summary>

```bash
pip install gdown
gdown "1jemBMiKonQ7rlSICRvpbE5W0wPrdl2lS" -O ckpts/deaging/bisenet.pth
```

</details>

---

## 7. 사용 방법

> 모든 명령은 **Anaconda Prompt** 또는 **PowerShell(conda 초기화 완료)** 에서 실행합니다.
> 반드시 `YN\` 루트 디렉토리에서 실행해야 합니다.

### 7.1 기본 실행

```cmd
conda activate deaging-lp
cd "C:\Users\사용자명\Desktop\YN"

python inference_deaging.py ^
    -s assets\examples\source\my_face.jpg ^
    -d assets\examples\driving\d0.mp4 ^
    -o animations\ ^
    --deaging_checkpoint ckpts\deaging\spade_model.pth ^
    --bisenet_checkpoint ckpts\deaging\bisenet.pth
```

> `^`는 Windows cmd의 줄 이음 문자입니다. 한 줄로 입력해도 됩니다.

**결과물:**
- `animations\my_face_deaged.png` — 디에이징된 정지 이미지 (중간 결과)
- `animations\my_face_deaged--d0.mp4` — 최종 애니메이션 영상

<details>
<summary>macOS / Linux</summary>

```bash
conda activate deaging-lp
cd "/path/to/YN"

python inference_deaging.py \
    -s assets/examples/source/my_face.jpg \
    -d assets/examples/driving/d0.mp4 \
    -o animations/ \
    --deaging_checkpoint ckpts/deaging/spade_model.pth \
    --bisenet_checkpoint ckpts/deaging/bisenet.pth
```

</details>

---

### 7.2 디에이징 강도 조절

`wrinkle_factor`, `pore_factor`, `redness_factor`는 모두 **0~1** 범위입니다.
값이 낮을수록 해당 노화 특징이 더 많이 제거됩니다.

```cmd
:: 주름만 강하게 제거 (0.1), 나머지는 약하게
python inference_deaging.py ^
    -s assets\examples\source\my_face.jpg ^
    -d assets\examples\driving\d0.mp4 ^
    --wrinkle_factor 0.1 ^
    --pore_factor 0.4 ^
    --redness_factor 0.6
```

```cmd
:: 전체 노화 특징을 최대로 제거
python inference_deaging.py ^
    -s assets\examples\source\my_face.jpg ^
    -d assets\examples\driving\d0.mp4 ^
    --wrinkle_factor 0.0 ^
    --pore_factor 0.0 ^
    --redness_factor 0.0
```

<details>
<summary>macOS / Linux</summary>

```bash
python inference_deaging.py \
    -s assets/examples/source/my_face.jpg \
    -d assets/examples/driving/d0.mp4 \
    --wrinkle_factor 0.1 \
    --pore_factor 0.4 \
    --redness_factor 0.6
```

</details>

---

### 7.3 디에이징 없이 LivePortrait만 실행

```cmd
python inference_deaging.py ^
    -s assets\examples\source\my_face.jpg ^
    -d assets\examples\driving\d0.mp4 ^
    --skip_deaging True
```

> 원본 `inference.py`와 동일하게 동작합니다.

---

### 7.4 애니메이션 영역 지정

LivePortrait의 `--animation_region` 옵션으로 움직임 범위를 제한할 수 있습니다.

```cmd
:: 표정만 전달 (포즈 고정)
python inference_deaging.py ^
    -s assets\examples\source\my_face.jpg ^
    -d assets\examples\driving\d0.mp4 ^
    --animation_region exp

:: 전체 움직임 (기본값)
python inference_deaging.py ^
    -s assets\examples\source\my_face.jpg ^
    -d assets\examples\driving\d0.mp4 ^
    --animation_region all
```

<details>
<summary>macOS / Linux</summary>

```bash
python inference_deaging.py \
    -s assets/examples/source/my_face.jpg \
    -d assets/examples/driving/d0.mp4 \
    --animation_region exp
```

</details>

---

### 7.5 디에이징 이미지만 생성 (Python에서 직접 사용)

애니메이션 없이 디에이징 결과만 확인하고 싶을 때:

```python
import cv2
from src.deaging.deaging_pipeline import DeAgingPipeline

pipeline = DeAgingPipeline(
    checkpoint_path="ckpts/deaging/spade_model.pth",
    bisenet_path="ckpts/deaging/bisenet.pth",
    wrinkle_factor=0.2,
    pore_factor=0.3,
    redness_factor=0.4,
)

img = cv2.imread("my_face.jpg")
deaged = pipeline.deage_image(img)
cv2.imwrite("my_face_deaged.jpg", deaged)
```

---

## 8. 파라미터 설명

### 디에이징 파라미터

| 파라미터 | 기본값 | 설명 |
|----------|--------|------|
| `--deaging_checkpoint` | `ckpts\deaging\spade_model.pth` | SPADE Generator 체크포인트 경로 |
| `--bisenet_checkpoint` | `ckpts\deaging\bisenet.pth` | BiSeNet 가중치 경로 |
| `--wrinkle_factor` | `0.3` | 주름 감소 강도 (0=완전 제거, 1=원본 유지) |
| `--pore_factor` | `0.3` | 모공 감소 강도 |
| `--redness_factor` | `0.5` | 홍조 감소 강도 |
| `--edit_method` | `contrast` | `contrast` (평균 유지, 권장) 또는 `scale` |
| `--blend_skin` | `True` | 피부 영역에만 합성하여 경계를 자연스럽게 처리 |
| `--skip_deaging` | `False` | True이면 디에이징을 건너뜀 |

### LivePortrait 주요 파라미터

| 파라미터 | 기본값 | 설명 |
|----------|--------|------|
| `-s` / `--source` | — | 소스 이미지 경로 (필수) |
| `-d` / `--driving` | — | 드라이빙 영상 경로 (필수) |
| `-o` / `--output_dir` | `animations\` | 결과물 저장 폴더 |
| `--animation_region` | `all` | `all` / `exp` / `pose` / `lip` / `eyes` |
| `--driving_option` | `expression-friendly` | 드라이빙 모드 |
| `--driving_multiplier` | `1.0` | 움직임 강도 배율 |
| `--flag_stitching` | `True` | 얼굴 외곽 자연스럽게 연결 |
| `--flag_relative_motion` | `True` | 상대적 동작 사용 |
| `--flag_do_crop` | `True` | 얼굴 자동 크롭 |
| `--flag_pasteback` | `True` | 원본 해상도로 복원 |
| `--flag_force_cpu` | `False` | True이면 GPU 없이 CPU 강제 실행 |

---

## 9. 문제 해결

### ❌ `CUDA out of memory`

```cmd
python inference_deaging.py ... --flag_force_cpu True
```

또는 소스 이미지 해상도를 1280px 이하로 줄인 후 재시도합니다.

---

### ❌ `FileNotFoundError: ckpts\deaging\spade_model.pth`

학습된 SPADE 체크포인트를 해당 경로에 배치했는지 확인합니다.

```cmd
dir ckpts\deaging\
```

파일이 없으면 [6.2 (A)](#a-spade-디에이징-체크포인트--ckptsdeagingspade_modelpth) 항목을 참고하세요.

---

### ❌ `FileNotFoundError: ckpts\deaging\bisenet.pth`

BiSeNet 가중치를 다운로드합니다.

```cmd
pip install gdown
gdown "1jemBMiKonQ7rlSICRvpbE5W0wPrdl2lS" -O ckpts\deaging\bisenet.pth
```

---

### ❌ 디에이징 결과가 자연스럽지 않음

1. `--edit_method contrast` 사용 여부 확인 (기본값)
2. `--blend_skin True` 설정 여부 확인 (기본값)
3. factor 값을 `0.0`이 아닌 `0.2~0.4` 범위로 조정 (너무 낮으면 피부 경계가 부자연스러워짐)

---

### ❌ `No face detected` — 얼굴 탐지 실패

- 얼굴이 정면을 향하고, 충분히 크게 찍힌 사진을 사용하세요.
- 탐지 임계값을 낮춰 재시도합니다.

```cmd
python inference_deaging.py ... --det_thresh 0.05
```

---

### ❌ FFmpeg 관련 오류

```cmd
:: 설치 확인
ffmpeg -version
```

출력이 없으면 설치되지 않은 것입니다. [4.5 FFmpeg 설치](#45-ffmpeg-설치) 항목을 참고하세요.
설치 후 반드시 **새 cmd 창**을 열어야 PATH가 적용됩니다.

<details>
<summary>macOS / Linux</summary>

```bash
ffmpeg -version

# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt-get update && sudo apt-get install -y ffmpeg
```

</details>

---

### ❌ `ImportError: cannot import name 'SPADEGenerator'`

실행 위치가 `YN\` 루트인지 확인합니다.

```cmd
cd "C:\Users\사용자명\Desktop\YN"
python inference_deaging.py ...
```

---

### ❌ `conda: command not found` (PowerShell)

Anaconda Prompt 대신 PowerShell을 사용하는 경우, conda 초기화가 필요합니다.

```powershell
conda init powershell
# PowerShell을 닫고 다시 열기
conda activate deaging-lp
```

---

### ❌ `robocopy` 실행 후 파일이 없는 경우

robocopy 대신 xcopy를 사용합니다.

```cmd
xcopy _lp_tmp\* . /E /Y /H
rmdir /s /q _lp_tmp
```

---

## 참고

- [LivePortrait 원본 레포](https://github.com/KlingAIResearch/LivePortrait)
- [HighRes-Face-DeAging-SPADE 원본 레포](https://github.com/imxuno/HighRes-Face-DeAging-SPADE)
- [BiSeNet 논문](https://arxiv.org/abs/1808.00897)
- [SPADE 논문](https://arxiv.org/abs/1903.07291)
- [PyTorch 공식 설치 가이드](https://pytorch.org/get-started/locally/)
- [FFmpeg 공식 다운로드](https://ffmpeg.org/download.html)
