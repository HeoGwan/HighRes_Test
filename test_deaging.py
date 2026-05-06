# coding: utf-8
"""
HighRes-Face-DeAging-SPADE 독립 테스트 스크립트

LivePortrait 없이 디에이징 모델만 단독으로 테스트합니다.
모델 로드, 피부 마스크 추출, 조건맵 생성, Generator 추론 각 단계를
순서대로 검증하고 결과 이미지를 저장합니다.

사용법:
  # 단일 이미지 기본 테스트
  python test_deaging.py --input my_face.jpg

  # 비교 이미지 + 디버그 맵 저장
  python test_deaging.py --input my_face.jpg --save_comparison --save_debug

  # 폴더 전체 배치 테스트
  python test_deaging.py --input_dir images/ --save_comparison --save_debug

  # 파라미터 조절 테스트
  python test_deaging.py --input my_face.jpg --wrinkle_factor 0.1 --pore_factor 0.1 --redness_factor 0.3
"""

import argparse
import os
import os.path as osp
import sys
import time

# ─────────────────────────────────────────────
# 이 스크립트가 있는 디렉토리(YN/)를 sys.path 맨 앞에 삽입.
# Python이 설치된 다른 패키지보다 로컬 src/deaging/ 을 우선 탐색하게 한다.
# ─────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import cv2
import numpy as np
import torch


# ─────────────────────────────────────────────
# 이미지 확장자 허용 목록
# ─────────────────────────────────────────────
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HighRes-Face-DeAging-SPADE 독립 테스트",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    # ── 입출력 ──────────────────────────────────────────────────────────────
    io = parser.add_argument_group("입출력")
    io.add_argument(
        "--input", "-i", type=str, default=None,
        help="테스트할 이미지 경로 (단일 파일)\n예: --input my_face.jpg",
    )
    io.add_argument(
        "--input_dir", type=str, default=None,
        help="테스트할 이미지 폴더 (배치 모드)\n예: --input_dir images/",
    )
    io.add_argument(
        "--output_dir", "-o", type=str, default="test_deaging_results",
        help="결과물 저장 폴더 (기본: test_deaging_results)",
    )

    # ── 모델 경로 ────────────────────────────────────────────────────────────
    model = parser.add_argument_group("모델 경로")
    model.add_argument(
        "--deaging_checkpoint", type=str,
        default="ckpts/deaging/spade_model.pth",
        help="SPADE 디에이징 체크포인트 경로",
    )
    model.add_argument(
        "--bisenet_checkpoint", type=str,
        default="ckpts/deaging/bisenet.pth",
        help="BiSeNet 가중치 경로",
    )

    # ── 디에이징 파라미터 ────────────────────────────────────────────────────
    da = parser.add_argument_group("디에이징 파라미터 (0=완전 제거, 1=원본 유지)")
    da.add_argument("--wrinkle_factor", type=float, default=0.3,
                    help="주름 감소 강도 (기본 0.3)")
    da.add_argument("--pore_factor", type=float, default=0.3,
                    help="모공 감소 강도 (기본 0.3)")
    da.add_argument("--redness_factor", type=float, default=0.5,
                    help="홍조 감소 강도 (기본 0.5)")
    da.add_argument(
        "--edit_method", type=str, default="contrast",
        choices=["contrast", "scale"],
        help="조건맵 편집 방식:\n  contrast - 평균 유지하며 대비 감소 (권장)\n  scale    - 0 방향으로 스케일",
    )
    da.add_argument(
        "--blend_skin", default=True, action="store_true",
        help="피부 영역에만 합성 (경계 자연스럽게, 기본 True)",
    )
    da.add_argument(
        "--no_blend_skin", dest="blend_skin", action="store_false",
        help="전체 이미지에 Generator 출력 적용 (--blend_skin 비활성화)",
    )

    # ── 출력 옵션 ────────────────────────────────────────────────────────────
    out = parser.add_argument_group("출력 옵션")
    out.add_argument(
        "--save_comparison", action="store_true",
        help="원본 / 디에이징 비교 이미지 저장\n(--save_debug와 함께 사용하면 6분할 그리드 저장)",
    )
    out.add_argument(
        "--save_debug", action="store_true",
        help="중간 과정 맵 저장:\n  피부 마스크, 주름맵, 모공맵, 홍조맵, 조건맵 diff",
    )

    # ── 하드웨어 ─────────────────────────────────────────────────────────────
    hw = parser.add_argument_group("하드웨어")
    hw.add_argument(
        "--force_cpu", action="store_true",
        help="GPU가 있어도 CPU 강제 사용",
    )

    return parser.parse_args()


# ─────────────────────────────────────────────
# 시스템 정보 출력
# ─────────────────────────────────────────────
def print_system_info() -> None:
    sep = "=" * 60
    print(sep)
    print("  [시스템 정보]")
    print(sep)
    print(f"  Python  : {sys.version.split()[0]}")
    print(f"  PyTorch : {torch.__version__}")
    if torch.cuda.is_available():
        dev = torch.cuda.get_device_properties(0)
        print(f"  CUDA    : {torch.version.cuda}")
        print(f"  GPU     : {dev.name}")
        print(f"  VRAM    : {dev.total_memory / 1024**3:.1f} GB")
    else:
        print("  GPU     : 사용 불가 — CPU 모드로 실행됩니다")
    print(sep + "\n")


# ─────────────────────────────────────────────
# 시각화 유틸
# ─────────────────────────────────────────────
def _map_to_heatmap(arr: np.ndarray) -> np.ndarray:
    """float32 [0,1] 단채널 → BGR 히트맵 (JET 컬러맵)."""
    vis = (arr * 255).clip(0, 255).astype(np.uint8)
    return cv2.applyColorMap(vis, cv2.COLORMAP_JET)


def _labeled(img: np.ndarray, text: str) -> np.ndarray:
    """이미지 좌상단에 텍스트 레이블을 붙인다."""
    out = img.copy()
    # 외곽선 (검정) + 본문 (흰색)
    for thickness, color in [(3, (0, 0, 0)), (1, (255, 255, 255))]:
        cv2.putText(out, text, (8, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, thickness, cv2.LINE_AA)
    return out


def make_comparison_grid(
    original: np.ndarray,
    deaged: np.ndarray,
    debug: dict | None = None,
) -> np.ndarray:
    """
    비교 그리드 이미지를 생성한다.

    debug=None  → 2열:  [원본 | 디에이징]
    debug 있음  → 상단 2열 + 하단 4열(마스크·주름·모공·홍조)
    """
    H, W = original.shape[:2]

    top = np.hstack([
        _labeled(original, "Original"),
        _labeled(deaged,   "De-Aged"),
    ])

    if debug is None:
        return top

    # 하단 디버그 맵: 각 256×256 → 원본 크기로 리사이즈
    def _resize_map(arr):
        return cv2.resize(arr, (W, H), interpolation=cv2.INTER_LINEAR)

    debug_row = np.hstack([
        _labeled(_map_to_heatmap(_resize_map(debug["skin_mask"])),   "Skin Mask"),
        _labeled(_map_to_heatmap(_resize_map(debug["wrinkle_map"])), "Wrinkle"),
        _labeled(_map_to_heatmap(_resize_map(debug["pore_map"])),    "Pore"),
        _labeled(_map_to_heatmap(_resize_map(debug["redness_map"])), "Redness"),
    ])

    # 너비 맞추기: top(2W) → debug_row(4W) 기준으로 top에 좌우 패딩 추가
    gap = debug_row.shape[1] - top.shape[1]
    if gap > 0:
        left_pad  = gap // 2
        right_pad = gap - left_pad
        top = cv2.copyMakeBorder(top, 0, 0, left_pad, right_pad,
                                 cv2.BORDER_CONSTANT, value=(40, 40, 40))

    separator = np.full((6, debug_row.shape[1], 3), 60, dtype=np.uint8)
    return np.vstack([top, separator, debug_row])


# ─────────────────────────────────────────────
# 단계별 검증 출력
# ─────────────────────────────────────────────
def _check(label: str, ok: bool, detail: str = "") -> None:
    icon = "  [OK]" if ok else "  [FAIL]"
    msg  = f"{icon} {label}"
    if detail:
        msg += f"  ({detail})"
    print(msg)


# ─────────────────────────────────────────────
# 단일 이미지 테스트
# ─────────────────────────────────────────────
def test_single(pipeline, img_path: str, args: argparse.Namespace, out_dir: str) -> bool:
    base = osp.splitext(osp.basename(img_path))[0]

    # ── 이미지 로드 ─────────────────────────────────────────────────────────
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        print(f"  [FAIL] 이미지를 읽을 수 없습니다: {img_path}")
        return False

    H, W = img_bgr.shape[:2]
    _check("이미지 로드", True, f"{W}×{H} px")

    # ── 디에이징 실행 ────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    try:
        deaged_img, debug = pipeline.deage_image_debug(img_bgr)
    except Exception as e:
        print(f"  [FAIL] 디에이징 중 오류 발생: {e}")
        return False
    elapsed = time.perf_counter() - t0
    _check("디에이징 완료", True, f"{elapsed:.2f}초")

    # ── 디버그 정보 출력 ─────────────────────────────────────────────────────
    skin_coverage = float(debug["skin_mask"].mean()) * 100
    _check("피부 마스크", skin_coverage > 1.0, f"피부 영역 {skin_coverage:.1f}%")

    wrinkle_mean = float(debug["wrinkle_map"].mean()) * 100
    pore_mean    = float(debug["pore_map"].mean())    * 100
    redness_mean = float(debug["redness_map"].mean()) * 100
    print(f"       주름맵 평균강도  : {wrinkle_mean:.2f}%")
    print(f"       모공맵 평균강도  : {pore_mean:.2f}%")
    print(f"       홍조맵 평균강도  : {redness_mean:.2f}%")

    # 조건맵 감쇠 비율 (편집 전 → 후)
    orig_mean = debug["cond_orig"].mean()
    edit_mean = debug["cond_edit"].mean()
    if orig_mean > 1e-6:
        reduction = (1.0 - edit_mean / orig_mean) * 100
        print(f"       조건맵 평균 감쇠: {reduction:.1f}%")

    # ── 결과 이미지 저장 ─────────────────────────────────────────────────────
    deaged_path = osp.join(out_dir, f"{base}_deaged.png")
    cv2.imwrite(deaged_path, deaged_img)
    _check("디에이징 이미지 저장", True, deaged_path)

    # ── 비교 이미지 저장 ─────────────────────────────────────────────────────
    if args.save_comparison:
        grid = make_comparison_grid(
            img_bgr, deaged_img,
            debug if args.save_debug else None,
        )
        comp_path = osp.join(out_dir, f"{base}_comparison.png")
        cv2.imwrite(comp_path, grid)
        _check("비교 이미지 저장", True, comp_path)

    # ── 디버그 맵 저장 ───────────────────────────────────────────────────────
    if args.save_debug:
        debug_dir = osp.join(out_dir, "debug")
        os.makedirs(debug_dir, exist_ok=True)

        def _save_map(arr: np.ndarray, suffix: str) -> None:
            heatmap = _map_to_heatmap(arr)
            cv2.imwrite(osp.join(debug_dir, f"{base}_{suffix}.png"), heatmap)

        _save_map(debug["skin_mask"],   "mask")
        _save_map(debug["wrinkle_map"], "wrinkle")
        _save_map(debug["pore_map"],    "pore")
        _save_map(debug["redness_map"], "redness")

        # 조건맵 diff (편집 전 - 편집 후): 감쇠된 양을 시각화
        cond_diff = np.abs(debug["cond_orig"] - debug["cond_edit"])
        diff_mean = cond_diff.mean(axis=0)  # 채널 평균 → (S, S)
        _save_map(diff_mean / (diff_mean.max() + 1e-6), "cond_diff")

        # Generator 원시 출력 (블렌딩 전)
        cv2.imwrite(osp.join(debug_dir, f"{base}_fake_raw.png"), debug["fake_raw"])

        _check("디버그 맵 저장", True, debug_dir)

    return True


# ─────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────
def main() -> None:
    args = parse_args()
    print_system_info()

    # ── 입력 파일 목록 수집 ──────────────────────────────────────────────────
    if args.input:
        if not osp.exists(args.input):
            print(f"[오류] 입력 파일을 찾을 수 없습니다: {args.input}")
            sys.exit(1)
        image_paths = [args.input]
    elif args.input_dir:
        if not osp.isdir(args.input_dir):
            print(f"[오류] 입력 폴더를 찾을 수 없습니다: {args.input_dir}")
            sys.exit(1)
        image_paths = sorted([
            osp.join(args.input_dir, f)
            for f in os.listdir(args.input_dir)
            if osp.splitext(f)[1].lower() in _IMAGE_EXTS
        ])
    else:
        print("[오류] --input 또는 --input_dir 중 하나를 지정해야 합니다.")
        sys.exit(1)

    if not image_paths:
        print("[오류] 처리할 이미지 파일을 찾을 수 없습니다.")
        sys.exit(1)

    print(f"처리 대상: {len(image_paths)}개 이미지\n")

    # ── 모델 파일 존재 확인 ──────────────────────────────────────────────────
    print("[Step 1] 모델 파일 확인")
    all_ok = True
    for label, path in [
        ("SPADE 체크포인트", args.deaging_checkpoint),
        ("BiSeNet 가중치",   args.bisenet_checkpoint),
    ]:
        exists = osp.exists(path)
        _check(label, exists, path)
        if not exists:
            all_ok = False

    if not all_ok:
        print("\n모델 파일이 없습니다. DEAGING_TEST_GUIDE.md 의 '모델 파일 준비' 섹션을 참고하세요.")
        sys.exit(1)

    # ── 모델 로드 ────────────────────────────────────────────────────────────
    print("\n[Step 2] 모델 로드")
    import importlib
    import src.deaging.deaging_pipeline as _dp_mod
    importlib.reload(_dp_mod)                          # 캐시 무시, 파일 강제 재로드
    from src.deaging.deaging_pipeline import DeAgingPipeline
    _check("모듈 경로 확인", True, _dp_mod.__file__)   # 실제 로드된 파일 경로 출력

    device = "cpu" if args.force_cpu else "cuda"
    t_load = time.perf_counter()
    try:
        pipeline = DeAgingPipeline(
            checkpoint_path=args.deaging_checkpoint,
            bisenet_path=args.bisenet_checkpoint,
            device=device,
            wrinkle_factor=args.wrinkle_factor,
            pore_factor=args.pore_factor,
            redness_factor=args.redness_factor,
            edit_method=args.edit_method,
            blend_skin=args.blend_skin,
        )
    except Exception as e:
        print(f"  [FAIL] 모델 로드 실패: {e}")
        sys.exit(1)

    _check("모델 로드", True, f"{time.perf_counter() - t_load:.2f}초")
    _check("SPADE Generator", True,
           f"파라미터 {sum(p.numel() for p in pipeline.netG.parameters()):,}개")
    _check("BiSeNet", True,
           f"파라미터 {sum(p.numel() for p in pipeline.bisenet.parameters()):,}개")

    # ── 이미지별 테스트 실행 ─────────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    success, fail = 0, 0

    for i, img_path in enumerate(image_paths, 1):
        print(f"\n[Step 3 - {i}/{len(image_paths)}] {osp.basename(img_path)}")
        print("  " + "-" * 40)
        ok = test_single(pipeline, img_path, args, args.output_dir)
        if ok:
            success += 1
        else:
            fail += 1

    # ── 최종 요약 ────────────────────────────────────────────────────────────
    sep = "=" * 60
    print(f"\n{sep}")
    print("  [테스트 결과 요약]")
    print(sep)
    print(f"  성공 : {success}개")
    print(f"  실패 : {fail}개")
    print(f"  결과 : {osp.abspath(args.output_dir)}")
    if args.save_debug:
        print(f"  디버그맵: {osp.abspath(osp.join(args.output_dir, 'debug'))}")
    print(sep)

    if fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
