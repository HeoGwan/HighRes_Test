# coding: utf-8
"""
De-Aging + LivePortrait 통합 추론 스크립트

파이프라인:
  source image → [SPADE 디에이징] → deaged image → [LivePortrait 애니메이션] → output video

사용 예시:
  python inference_deaging.py \
      -s assets/examples/source/my_face.jpg \
      -d assets/examples/driving/d0.mp4 \
      -o animations/ \
      --deaging_checkpoint ckpts/deaging/spade_model.pth \
      --bisenet_checkpoint ckpts/deaging/bisenet.pth \
      --wrinkle_factor 0.3 \
      --pore_factor 0.3 \
      --redness_factor 0.5
"""

import copy
import os
import os.path as osp
import subprocess
from dataclasses import dataclass
from typing import Literal

import cv2
import tyro

from src.config.argument_config import ArgumentConfig
from src.config.crop_config import CropConfig
from src.config.inference_config import InferenceConfig
from src.live_portrait_pipeline import LivePortraitPipeline
from src.deaging.deaging_pipeline import DeAgingPipeline


@dataclass(repr=False)
class DeAgingArgumentConfig(ArgumentConfig):
    """LivePortrait 기본 설정에 디에이징 옵션을 추가한 설정 클래스."""

    # --- 디에이징 모델 경로 ---
    deaging_checkpoint: str = "ckpts/deaging/spade_model.pth"
    bisenet_checkpoint: str = "ckpts/deaging/bisenet.pth"

    # --- 디에이징 강도 (0~1: 낮을수록 더 많이 디에이징) ---
    wrinkle_factor: float = 0.3
    pore_factor: float = 0.3
    redness_factor: float = 0.5

    # --- 디에이징 편집 방식 ---
    edit_method: Literal["contrast", "scale"] = "contrast"
    blend_skin: bool = True

    # --- 디에이징 건너뛰기 (LivePortrait만 실행) ---
    skip_deaging: bool = False


def _partial_fields(target_class, kwargs: dict):
    return target_class(**{k: v for k, v in kwargs.items() if hasattr(target_class, k)})


def _check_ffmpeg() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except Exception:
        return False


def main():
    tyro.extras.set_accent_color("bright_cyan")
    args = tyro.cli(DeAgingArgumentConfig)

    # FFmpeg 경로 설정
    ffmpeg_dir = os.path.join(os.getcwd(), "ffmpeg")
    if osp.exists(ffmpeg_dir):
        os.environ["PATH"] += os.pathsep + ffmpeg_dir

    if not _check_ffmpeg():
        raise ImportError(
            "FFmpeg가 설치되지 않았습니다. https://ffmpeg.org/download.html 에서 설치하세요."
        )

    if not osp.exists(args.source):
        raise FileNotFoundError(f"소스 파일을 찾을 수 없습니다: {args.source}")
    if not osp.exists(args.driving):
        raise FileNotFoundError(f"드라이빙 영상을 찾을 수 없습니다: {args.driving}")

    os.makedirs(args.output_dir, exist_ok=True)

    # ── 디에이징 건너뛰기 모드 ──────────────────────────────────────────────
    if args.skip_deaging:
        print("[INFO] --skip_deaging=True: 디에이징 없이 LivePortrait만 실행합니다.")
        inference_cfg = _partial_fields(InferenceConfig, args.__dict__)
        crop_cfg = _partial_fields(CropConfig, args.__dict__)
        LivePortraitPipeline(inference_cfg=inference_cfg, crop_cfg=crop_cfg).execute(args)
        return

    # ── 디에이징 모델 파일 확인 ──────────────────────────────────────────────
    if not osp.exists(args.deaging_checkpoint):
        raise FileNotFoundError(
            f"디에이징 체크포인트를 찾을 수 없습니다: {args.deaging_checkpoint}\n"
            "학습된 SPADE 모델 파일을 해당 경로에 배치하세요."
        )
    if not osp.exists(args.bisenet_checkpoint):
        raise FileNotFoundError(
            f"BiSeNet 가중치를 찾을 수 없습니다: {args.bisenet_checkpoint}\n"
            "https://drive.google.com/file/d/154JgKpzCPW82qINcVieuPH3fZ2e0P812/view 에서 다운로드하세요."
        )

    # ══════════════════════════════════════════════════════════════════════════
    # Step 1: 소스 이미지 디에이징
    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n[Step 1/2] 소스 이미지 디에이징 중: {args.source}")

    source_img = cv2.imread(args.source)
    if source_img is None:
        raise ValueError(f"소스 이미지를 읽을 수 없습니다: {args.source}")

    deaging = DeAgingPipeline(
        checkpoint_path=args.deaging_checkpoint,
        bisenet_path=args.bisenet_checkpoint,
        wrinkle_factor=args.wrinkle_factor,
        pore_factor=args.pore_factor,
        redness_factor=args.redness_factor,
        edit_method=args.edit_method,
        blend_skin=args.blend_skin,
    )

    deaged_img = deaging.deage_image(source_img)

    source_base = osp.splitext(osp.basename(args.source))[0]
    deaged_path = osp.join(args.output_dir, f"{source_base}_deaged.png")
    cv2.imwrite(deaged_path, deaged_img)
    print(f"[Step 1/2] 디에이징 이미지 저장 완료: {deaged_path}")

    # ══════════════════════════════════════════════════════════════════════════
    # Step 2: 디에이징 이미지를 소스로 LivePortrait 애니메이션 실행
    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n[Step 2/2] LivePortrait 애니메이션 실행 중 (소스: {deaged_path})...")

    modified_args = copy.copy(args)
    modified_args.source = deaged_path

    inference_cfg = _partial_fields(InferenceConfig, modified_args.__dict__)
    crop_cfg = _partial_fields(CropConfig, modified_args.__dict__)

    LivePortraitPipeline(inference_cfg=inference_cfg, crop_cfg=crop_cfg).execute(modified_args)

    print(f"\n[완료] 결과물 저장 위치: {osp.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
