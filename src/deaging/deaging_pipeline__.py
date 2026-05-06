# coding: utf-8
"""
SPADE 기반 얼굴 디에이징 파이프라인.

입력: BGR numpy 이미지 (uint8)
출력: 디에이징된 BGR numpy 이미지 (uint8, 입력과 동일 해상도)
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .networks import SPADEGenerator
from .bisenet import BiSeNet
from .feature_extract import get_wrinkle_map, get_pore_map, get_redness_map

# BiSeNet 19-class face parsing 레이블 중 피부 영역
# 1=피부, 2=왼쪽 눈썹, 3=오른쪽 눈썹, 10=코, 14=목
_SKIN_LABELS = [1, 2, 3, 10, 14]

_BISENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_BISENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class DeAgingPipeline:
    """
    HighRes-Face-DeAging-SPADE 모델을 LivePortrait 파이프라인에 연결하는 래퍼.

    사용법:
        pipeline = DeAgingPipeline(
            checkpoint_path="ckpts/deaging/spade_model.pth",
            bisenet_path="ckpts/deaging/bisenet.pth",
        )
        deaged_bgr = pipeline.deage_image(source_bgr)
    """

    def __init__(
        self,
        checkpoint_path: str,
        bisenet_path: str,
        device: str = "cuda",
        img_size: int = 256,
        wrinkle_factor: float = 0.3,
        pore_factor: float = 0.3,
        redness_factor: float = 0.5,
        edit_method: str = "contrast",
        blend_skin: bool = True,
        mask_dilate: int = 6,
        mask_feather: int = 21,
    ):
        """
        Args:
            checkpoint_path: 학습된 SPADE Generator 체크포인트 경로 (.pth)
            bisenet_path:     BiSeNet 사전 학습 가중치 경로 (.pth)
            device:           "cuda" 또는 "cpu"
            img_size:         SPADE 모델 입력 해상도 (학습 시와 동일하게, 기본 256)
            wrinkle_factor:   주름 감소 강도 (0=완전 제거, 1=원본 유지)
            pore_factor:      모공 감소 강도
            redness_factor:   홍조 감소 강도
            edit_method:      "contrast" (권장) 또는 "scale"
            blend_skin:       True이면 피부 영역에만 합성 (경계 자연스럽게)
            mask_dilate:      피부 마스크 팽창 반경 (픽셀)
            mask_feather:     피부 마스크 페더링 커널 크기
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.img_size = img_size
        self.wrinkle_factor = wrinkle_factor
        self.pore_factor = pore_factor
        self.redness_factor = redness_factor
        self.edit_method = edit_method
        self.blend_skin = blend_skin
        self.mask_dilate = mask_dilate
        self.mask_feather = mask_feather

        print(f"[DeAging] 디바이스: {self.device}")
        self._load_models(checkpoint_path, bisenet_path)

    def _load_models(self, checkpoint_path: str, bisenet_path: str) -> None:
        print(f"[DeAging] SPADE 모델 로드 중: {checkpoint_path}")
        self.netG = SPADEGenerator(input_nc=3, label_nc=4, z_dim=256).to(self.device)
        state = torch.load(checkpoint_path, map_location="cpu")
        self.netG.load_state_dict(state, strict=True)
        self.netG.eval()

        print(f"[DeAging] BiSeNet 로드 중: {bisenet_path}")
        self.bisenet = BiSeNet(n_classes=19).to(self.device)
        bisenet_state = torch.load(bisenet_path, map_location="cpu")
        self.bisenet.load_state_dict(bisenet_state)
        self.bisenet.eval()

        print("[DeAging] 모델 로드 완료.")

    @torch.no_grad()
    def _get_skin_mask(self, img_bgr: np.ndarray) -> np.ndarray:
        """
        BiSeNet으로 피부 영역 이진 마스크를 추출한다.
        Returns: (H, W) float32, 0 또는 1
        """
        h, w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        img_512 = cv2.resize(img_rgb, (512, 512))
        img_t = torch.from_numpy(img_512.transpose(2, 0, 1)).float() / 255.0
        img_t = (img_t - _BISENET_MEAN) / _BISENET_STD
        img_t = img_t.unsqueeze(0).to(self.device)

        out = self.bisenet(img_t)[0]  # (1, 19, 512, 512)
        parsing = out.argmax(dim=1).squeeze().cpu().numpy()  # (512, 512)

        mask_512 = np.zeros((512, 512), dtype=np.float32)
        for label in _SKIN_LABELS:
            mask_512[parsing == label] = 1.0

        mask = cv2.resize(mask_512, (w, h), interpolation=cv2.INTER_NEAREST)
        return (mask > 0.5).astype(np.float32)

    @torch.no_grad()
    def deage_image(self, img_bgr: np.ndarray) -> np.ndarray:
        """
        BGR 얼굴 이미지를 디에이징한다.

        Args:
            img_bgr: (H, W, 3) uint8 BGR 이미지

        Returns:
            (H, W, 3) uint8 BGR 디에이징 이미지 (입력과 동일 해상도)
        """
        h_orig, w_orig = img_bgr.shape[:2]

        # 1. 피부 마스크 추출
        skin_mask = self._get_skin_mask(img_bgr)

        # 2. 모델 입력 크기로 리사이즈
        img_resized = cv2.resize(img_bgr, (self.img_size, self.img_size))
        mask_resized = cv2.resize(
            skin_mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST
        )
        mask_resized = (mask_resized > 0.5).astype(np.float32)

        # 3. 조건 맵 추출 (주름, 모공, 홍조)
        img_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
        wrinkle_map = get_wrinkle_map(img_gray, mask_resized)
        pore_map = get_pore_map(img_gray, mask_resized)
        redness_map = get_redness_map(img_resized, mask_resized)

        # 4. 이미지 텐서 변환: BGR → RGB → [-1, 1]
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_t = (
            torch.from_numpy(img_rgb.transpose(2, 0, 1)).float() / 127.5 - 1.0
        ).unsqueeze(0).to(self.device)

        # 5. 조건 맵 텐서 구성: (1, 4, H, W) = [redness, wrinkle, pore, mask]
        def _t(arr):
            return torch.from_numpy(arr).float().unsqueeze(0).unsqueeze(0).to(self.device)

        cond = torch.cat([_t(redness_map), _t(wrinkle_map), _t(pore_map)], dim=1)
        msk_t = _t(mask_resized)

        # 6. 노화 특징 감쇠
        factors = torch.tensor(
            [self.redness_factor, self.wrinkle_factor, self.pore_factor],
            device=self.device, dtype=torch.float32,
        ).view(1, 3, 1, 1)

        if self.edit_method == "contrast":
            cond_edit = self._edit_contrast(cond, msk_t, factors)
        else:
            cond_edit = self._edit_scale(cond, msk_t, factors)

        spade_input = torch.cat([cond_edit, msk_t], dim=1)  # (1, 4, H, W)

        # 7. SPADE Generator 순전파
        fake_img, _ = self.netG(img_t, spade_input)

        # 8. [0, 1] 변환 후 블렌딩
        fake_01 = torch.clamp((fake_img + 1.0) / 2.0, 0.0, 1.0)
        real_01 = torch.clamp((img_t + 1.0) / 2.0, 0.0, 1.0)

        if self.blend_skin:
            alpha = self._make_alpha(msk_t)
            alpha_3 = alpha.repeat(1, 3, 1, 1)
            out_01 = fake_01 * alpha_3 + real_01 * (1.0 - alpha_3)
        else:
            out_01 = fake_01

        # 9. 텐서 → BGR numpy uint8
        out_np = out_01.squeeze(0).permute(1, 2, 0).cpu().numpy()
        out_np = (out_np * 255.0).clip(0, 255).astype(np.uint8)
        out_bgr = cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)

        # 10. 원본 해상도로 복원
        if (h_orig, w_orig) != (self.img_size, self.img_size):
            out_bgr = cv2.resize(out_bgr, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)

        return out_bgr

    def _make_alpha(self, mask: torch.Tensor) -> torch.Tensor:
        alpha = mask.clone()
        if self.mask_dilate > 0:
            k = 2 * self.mask_dilate + 1
            alpha = F.max_pool2d(alpha, kernel_size=k, stride=1, padding=self.mask_dilate)
        if self.mask_feather > 0:
            k = self.mask_feather if self.mask_feather % 2 == 1 else self.mask_feather + 1
            alpha = F.avg_pool2d(alpha, kernel_size=k, stride=1, padding=k // 2)
        return torch.clamp(alpha, 0.0, 1.0)

    def _edit_contrast(self, cond: torch.Tensor, mask: torch.Tensor, factors: torch.Tensor) -> torch.Tensor:
        """평균을 유지하면서 대비(분산)만 줄여 노화 특징을 완화한다."""
        eps = 1e-6
        m_sum = mask.sum(dim=(2, 3), keepdim=True).clamp_min(eps)
        mu = (cond * mask).sum(dim=(2, 3), keepdim=True) / m_sum
        out = mu + factors * (cond - mu)
        out = torch.clamp(out, 0.0, 1.0)
        out = out * mask + cond * (1.0 - mask)
        return out

    def _edit_scale(self, cond: torch.Tensor, mask: torch.Tensor, factors: torch.Tensor) -> torch.Tensor:
        """조건 맵을 0 방향으로 스케일한다."""
        out = torch.clamp(cond * factors, 0.0, 1.0)
        out = out * mask + cond * (1.0 - mask)
        return out
