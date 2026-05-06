# HighRes-Face-DeAging-SPADE 테스트 가이드

> **기준 OS: Windows 10/11**  
> macOS / Linux 명령어는 각 단계 하단의 접기 메뉴에서 확인하세요.

## 목차
1. [개요](#1-개요)
2. [테스트 전 체크리스트](#2-테스트-전-체크리스트)
3. [모델 파일 준비](#3-모델-파일-준비)
4. [기본 테스트 실행](#4-기본-테스트-실행)
5. [출력 결과 확인 방법](#5-출력-결과-확인-방법)
6. [디버그 모드 실행](#6-디버그-모드-실행)
7. [디버그 맵 해석 방법](#7-디버그-맵-해석-방법)
8. [배치 테스트](#8-배치-테스트)
9. [파라미터 튜닝](#9-파라미터-튜닝)
10. [문제 해결](#10-문제-해결)

---

## 1. 개요

`test_deaging.py`는 **디에이징 모델만 단독으로 테스트**하는 스크립트입니다.  
LivePortrait 없이 SPADE 모델이 정상 동작하는지 단계별로 검증합니다.

### 테스트 스크립트가 검증하는 항목

| 단계 | 검증 내용 |
|------|-----------|
| **Step 1** | SPADE 체크포인트, BiSeNet 가중치 파일 존재 여부 |
| **Step 2** | 모델 로드 성공 여부, 파라미터 수 확인 |
| **Step 3** | 이미지 로드 → 디에이징 추론 → 결과 저장 |

### 출력 파일 구조

```
test_deaging_results\
├── {이름}_deaged.png          # 디에이징 결과 이미지 (항상 생성)
├── {이름}_comparison.png      # 원본/결과 비교 그리드 (--save_comparison)
└── debug\                     # 중간 과정 맵 (--save_debug)
    ├── {이름}_mask.png        # BiSeNet 피부 마스크
    ├── {이름}_wrinkle.png     # 주름 특징맵
    ├── {이름}_pore.png        # 모공 특징맵
    ├── {이름}_redness.png     # 홍조 특징맵
    ├── {이름}_cond_diff.png   # 조건맵 감쇠 시각화 (편집 전-후 차이)
    └── {이름}_fake_raw.png    # 블렌딩 전 Generator 원시 출력
```

---

## 2. 테스트 전 체크리스트

테스트 실행 전에 아래 항목을 모두 확인하세요.

- [ ] `conda activate deaging-lp` 가상 환경 활성화
- [ ] `YN\` 루트 디렉토리에서 실행
- [ ] `ckpts\deaging\spade_model.pth` 파일 존재
- [ ] `ckpts\deaging\bisenet.pth` 파일 존재
- [ ] 테스트할 얼굴 이미지 준비 (JPG / PNG, 정면 얼굴 권장)

파일 존재 여부 빠른 확인:

```cmd
dir ckpts\deaging\
```

출력 예시 (정상):
```
2026-05-06  14:00    234,567,890 spade_model.pth
2026-05-06  14:00     49,548,960 bisenet.pth
```

---

## 3. 모델 파일 준비

### 3.1 SPADE 디에이징 체크포인트

HighRes-Face-DeAging-SPADE 레포에서 학습된 Generator 가중치 파일입니다.

```cmd
:: ckpts\deaging 폴더 생성
mkdir ckpts\deaging

:: 학습 결과 파일을 복사 (경로는 실제 위치로 수정)
copy "C:\path\to\HighRes-Face-DeAging-SPADE\checkpoints\netG_epoch_XX.pth" ^
     "ckpts\deaging\spade_model.pth"
```

> 체크포인트 파일명이 다를 경우 `spade_model.pth`로 이름을 바꿔서 배치하거나,  
> `--deaging_checkpoint` 옵션으로 실제 경로를 직접 지정하세요.

<details>
<summary>macOS / Linux</summary>

```bash
mkdir -p ckpts/deaging
cp /path/to/HighRes-Face-DeAging-SPADE/checkpoints/netG_epoch_XX.pth \
   ckpts/deaging/spade_model.pth
```

</details>

### 3.2 BiSeNet 사전 학습 가중치

피부 영역 분할에 사용하는 BiSeNet (19-class face parsing) 공개 가중치입니다.

```cmd
pip install gdown
gdown "1jemBMiKonQ7rlSICRvpbE5W0wPrdl2lS" -O ckpts\deaging\bisenet.pth
```

gdown이 실패하는 경우 수동 다운로드:
1. [Google Drive 링크](https://drive.google.com/file/d/154JgKpzCPW82qINcVieuPH3fZ2e0P812/view) 접속
2. `79999_iter.pth` 다운로드
3. `ckpts\deaging\bisenet.pth` 경로로 이동 및 이름 변경

<details>
<summary>macOS / Linux</summary>

```bash
pip install gdown
gdown "1jemBMiKonQ7rlSICRvpbE5W0wPrdl2lS" -O ckpts/deaging/bisenet.pth
```

</details>

---

## 4. 기본 테스트 실행

### 4.1 최소 실행 (결과 이미지만 저장)

```cmd
conda activate deaging-lp
cd "C:\Users\사용자명\Desktop\YN"

python test_deaging.py --input assets\examples\source\s0.jpg
```

<details>
<summary>macOS / Linux</summary>

```bash
conda activate deaging-lp
cd "/path/to/YN"

python test_deaging.py --input assets/examples/source/s0.jpg
```

</details>

### 4.2 비교 이미지 포함 실행 (권장)

```cmd
python test_deaging.py ^
    --input assets\examples\source\s0.jpg ^
    --save_comparison ^
    --save_debug
```

### 4.3 정상 실행 시 콘솔 출력 예시

```
============================================================
  [시스템 정보]
============================================================
  Python  : 3.10.14
  PyTorch : 2.4.0+cu118
  CUDA    : 11.8
  GPU     : NVIDIA GeForce RTX 3080
  VRAM    : 10.0 GB
============================================================

처리 대상: 1개 이미지

[Step 1] 모델 파일 확인
  [OK] SPADE 체크포인트  (ckpts\deaging\spade_model.pth)
  [OK] BiSeNet 가중치    (ckpts\deaging\bisenet.pth)

[Step 2] 모델 로드
[DeAging] 디바이스: cuda
[DeAging] SPADE 모델 로드 중: ckpts\deaging\spade_model.pth
[DeAging] BiSeNet 로드 중: ckpts\deaging\bisenet.pth
[DeAging] 모델 로드 완료.
  [OK] 모델 로드            (1.83초)
  [OK] SPADE Generator    (파라미터 57,832,451개)
  [OK] BiSeNet            (파라미터 13,150,483개)

[Step 3 - 1/1] s0.jpg
  ----------------------------------------
  [OK] 이미지 로드          (512×512 px)
  [OK] 디에이징 완료        (0.34초)
  [OK] 피부 마스크          (피부 영역 43.2%)
       주름맵 평균강도  : 8.45%
       모공맵 평균강도  : 5.31%
       홍조맵 평균강도  : 6.12%
       조건맵 평균 감쇠: 71.3%
  [OK] 디에이징 이미지 저장 (test_deaging_results\s0_deaged.png)
  [OK] 비교 이미지 저장     (test_deaging_results\s0_comparison.png)
  [OK] 디버그 맵 저장       (test_deaging_results\debug)

============================================================
  [테스트 결과 요약]
  성공 : 1개
  실패 : 0개
  결과 : C:\...\YN\test_deaging_results
============================================================
```

---

## 5. 출력 결과 확인 방법

### 5.1 `{이름}_deaged.png` — 디에이징 결과

가장 중요한 파일입니다. 원본 이미지와 비교해서 아래 항목을 확인하세요.

| 확인 항목 | 정상 | 비정상 |
|-----------|------|--------|
| 얼굴 동일성 | 동일 인물로 인식 가능 | 얼굴 구조 무너짐, 귀·눈 위치 왜곡 |
| 피부 질감 | 피부가 매끄럽게 처리됨 | 전체가 흐리거나 색조 이상 |
| 경계 자연스러움 | 피부와 비피부 경계 자연스러움 | 얼굴 주변에 뚜렷한 경계선 |
| 배경 보존 | 배경 그대로 유지 | 배경도 변색·왜곡됨 |

### 5.2 `{이름}_comparison.png` — 비교 그리드

`--save_comparison`만 사용 시 → 좌우 2분할: **원본 | 디에이징**  
`--save_comparison --save_debug` 함께 사용 시 → 상하 분할:

```
┌─────────────────────┬─────────────────────┐
│     Original        │      De-Aged         │  ← 상단 2열
├──────┬──────┬───────┴────────┬─────────────┤
│ Skin │Wrinkle│    Pore       │  Redness    │  ← 하단 4열 (JET 히트맵)
│ Mask │  Map  │     Map       │    Map      │
└──────┴───────┴───────────────┴─────────────┘
```

---

## 6. 디버그 모드 실행

내부 과정을 상세히 확인하고 싶을 때 사용합니다.

```cmd
python test_deaging.py ^
    --input assets\examples\source\s0.jpg ^
    --save_comparison ^
    --save_debug ^
    --output_dir debug_output
```

<details>
<summary>macOS / Linux</summary>

```bash
python test_deaging.py \
    --input assets/examples/source/s0.jpg \
    --save_comparison \
    --save_debug \
    --output_dir debug_output
```

</details>

---

## 7. 디버그 맵 해석 방법

모든 맵은 **JET 컬러맵** (파랑=낮음 → 초록 → 빨강=높음)으로 시각화됩니다.

### 7.1 `_mask.png` — BiSeNet 피부 마스크

| 색 | 의미 |
|----|------|
| 빨강 (1.0) | 피부로 분류된 영역 (얼굴, 눈썹, 코, 목) |
| 파랑 (0.0) | 피부 외 영역 (눈, 입술, 머리카락, 배경 등) |

**정상**: 얼굴 피부 영역이 빨갛게 표시되고, 눈·입술·머리카락은 파랗게 표시  
**비정상**: 피부 영역이 전혀 없거나(전체 파랑) → BiSeNet 가중치 파일 문제  
**비정상**: 배경까지 전부 빨강 → 모델 가중치가 올바르지 않음

### 7.2 `_wrinkle.png` — 주름 특징맵

주름, 잔주름, 굵은 주름 등 **텍스처 엣지**를 강조합니다.

| 색 | 의미 |
|----|------|
| 빨강·노랑 (높음) | 주름이 진한 부위 (이마, 눈가, 팔자) |
| 파랑 (낮음) | 매끄러운 피부 또는 피부 외 영역 |

**정상**: 이마나 눈가 주변에 빨강 영역이 집중  
**비정상**: 맵 전체가 균일한 단색 → feature_extract.py 문제 가능성

### 7.3 `_pore.png` — 모공 특징맵

DoG(Difference of Gaussians) 필터로 **미세 구조**를 강조합니다.

| 색 | 의미 |
|----|------|
| 빨강·노랑 (높음) | 모공이 두드러진 부위 (코, 볼) |
| 파랑 (낮음) | 매끄러운 부위 |

### 7.4 `_redness.png` — 홍조 특징맵

LAB 색공간의 a채널(빨강-초록 축)로 **피부 붉은 기**를 강조합니다.

| 색 | 의미 |
|----|------|
| 빨강·노랑 (높음) | 홍조·혈색이 강한 부위 (볼, 코끝) |
| 파랑 (낮음) | 붉은 기가 적은 부위 |

### 7.5 `_cond_diff.png` — 조건맵 감쇠 시각화

**편집 전 조건맵 − 편집 후 조건맵**의 차이를 시각화합니다.  
즉, "어느 부위의 노화 특징이 얼마나 줄었는지"를 보여줍니다.

| 색 | 의미 |
|----|------|
| 빨강 (높음) | 해당 부위 노화 특징이 많이 감쇠됨 |
| 파랑 (낮음) | 거의 변화 없음 |

**정상**: factor를 낮게 설정할수록 빨강 면적이 넓고 강해야 함  
**비정상**: 항상 전체 파랑 → 조건맵이 0으로 추출되는 문제 (이미지 품질 또는 마스크 문제)

### 7.6 `_fake_raw.png` — 블렌딩 전 Generator 출력

`--blend_skin` 이전의 Generator 원시 출력입니다.  
배경도 Generator가 재생성한 모습이라 배경이 왜곡되거나 색이 다를 수 있습니다.  
이 파일과 `_deaged.png`를 비교하면 블렌딩 효과를 확인할 수 있습니다.

---

## 8. 배치 테스트

여러 이미지를 한 번에 처리합니다.

```cmd
:: 폴더 안 이미지 전체 처리
python test_deaging.py ^
    --input_dir assets\examples\source ^
    --save_comparison ^
    --save_debug ^
    --output_dir test_deaging_results
```

<details>
<summary>macOS / Linux</summary>

```bash
python test_deaging.py \
    --input_dir assets/examples/source \
    --save_comparison \
    --save_debug \
    --output_dir test_deaging_results
```

</details>

지원 이미지 형식: `.jpg` `.jpeg` `.png` `.bmp` `.webp` `.tiff`

---

## 9. 파라미터 튜닝

### 9.1 factor 값에 따른 디에이징 강도 비교

동일 이미지에 대해 factor를 바꿔가며 결과를 비교합니다.

```cmd
:: 약한 디에이징
python test_deaging.py --input my_face.jpg ^
    --wrinkle_factor 0.7 --pore_factor 0.7 --redness_factor 0.8 ^
    --output_dir test_mild

:: 중간 디에이징 (기본값)
python test_deaging.py --input my_face.jpg ^
    --wrinkle_factor 0.3 --pore_factor 0.3 --redness_factor 0.5 ^
    --output_dir test_medium

:: 강한 디에이징
python test_deaging.py --input my_face.jpg ^
    --wrinkle_factor 0.0 --pore_factor 0.0 --redness_factor 0.2 ^
    --output_dir test_strong
```

<details>
<summary>macOS / Linux</summary>

```bash
python test_deaging.py --input my_face.jpg \
    --wrinkle_factor 0.7 --pore_factor 0.7 --redness_factor 0.8 \
    --output_dir test_mild

python test_deaging.py --input my_face.jpg \
    --wrinkle_factor 0.3 --pore_factor 0.3 --redness_factor 0.5 \
    --output_dir test_medium

python test_deaging.py --input my_face.jpg \
    --wrinkle_factor 0.0 --pore_factor 0.0 --redness_factor 0.2 \
    --output_dir test_strong
```

</details>

### 9.2 편집 방식 비교 (contrast vs scale)

```cmd
:: contrast 방식 (평균 유지, 권장)
python test_deaging.py --input my_face.jpg ^
    --edit_method contrast --output_dir test_contrast

:: scale 방식 (0 방향 스케일)
python test_deaging.py --input my_face.jpg ^
    --edit_method scale --output_dir test_scale
```

### 9.3 블렌딩 효과 비교

```cmd
:: 피부 영역에만 합성 (기본, 경계 자연스러움)
python test_deaging.py --input my_face.jpg --output_dir test_blend_on

:: 전체 이미지에 Generator 출력 적용 (배경도 변경됨)
python test_deaging.py --input my_face.jpg --no_blend_skin --output_dir test_blend_off
```

---

## 10. 문제 해결

### ❌ `[FAIL] SPADE 체크포인트` — 파일 없음

```cmd
dir ckpts\deaging\
```

파일이 없으면 [3.1 섹션](#31-spade-디에이징-체크포인트)을 참고해서 배치하세요.

---

### ❌ `RuntimeError: Error(s) in loading state_dict`

체크포인트 구조가 맞지 않는 경우입니다.  
학습 시 사용한 `SPADEGenerator` 설정(`input_nc`, `label_nc`, `z_dim`)과 일치하는 체크포인트인지 확인하세요.

현재 코드의 기댓값:
```
SPADEGenerator(input_nc=3, label_nc=4, z_dim=256)
```

---

### ❌ `피부 마스크` 피부 영역 0.0% — 마스크가 비어 있음

BiSeNet이 피부를 인식하지 못한 경우입니다.

1. `_mask.png` 디버그 파일 확인 → 전체가 파랗게 나오면 BiSeNet 문제
2. BiSeNet 가중치(`bisenet.pth`)를 다시 다운로드하세요
3. 입력 이미지에 얼굴이 명확히 보이는지 확인

---

### ❌ `조건맵 평균 감쇠` 값이 0% — 조건맵이 추출되지 않음

`--save_debug`로 `_wrinkle.png`, `_pore.png`, `_redness.png`를 확인합니다.  
맵이 전체 파랑(값이 0)이면:

- 이미지 해상도가 너무 낮거나 (64×64 이하) 얼굴이 너무 작은 경우
- 피부 마스크가 비어 있어 마스크 내부 픽셀 수가 부족한 경우  
  → `_mask.png` 확인 후 BiSeNet 문제 먼저 해결

---

### ❌ 디에이징 결과가 전체적으로 흐리거나 색이 이상함

`fake_raw.png` 확인:
- **`fake_raw`는 정상인데 `deaged`가 이상** → 블렌딩 알파 마스크 문제 (마스크 확인)
- **`fake_raw` 자체가 이상** → 체크포인트가 충분히 학습되지 않았거나 epoch이 부족한 경우

factor 값을 1.0으로 설정해서 "원본 재생성" 테스트:
```cmd
python test_deaging.py --input my_face.jpg ^
    --wrinkle_factor 1.0 --pore_factor 1.0 --redness_factor 1.0 ^
    --save_debug --output_dir test_reconstruction
```
결과가 입력 이미지와 유사하면 Generator는 정상입니다.

---

### ❌ `CUDA out of memory`

```cmd
python test_deaging.py --input my_face.jpg --force_cpu
```

또는 입력 이미지 크기를 줄인 후(1280×1280 이하) 재시도하세요.

---

### ❌ `ImportError: cannot import name 'DeAgingPipeline'`

`YN\` 루트 디렉토리에서 실행하고 있는지 확인하세요.

```cmd
cd "C:\Users\사용자명\Desktop\YN"
python test_deaging.py ...
```

<details>
<summary>macOS / Linux</summary>

```bash
cd "/path/to/YN"
python test_deaging.py ...
```

</details>

---

## 참고

- 테스트가 통과하면 [GUIDE.md](GUIDE.md)를 참고해 LivePortrait와 통합 실행하세요.
- [HighRes-Face-DeAging-SPADE 원본 레포](https://github.com/imxuno/HighRes-Face-DeAging-SPADE)
- [BiSeNet 논문](https://arxiv.org/abs/1808.00897)
