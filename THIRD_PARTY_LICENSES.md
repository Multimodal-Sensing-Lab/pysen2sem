# Third-party components and licensing

PySen2Sem itself is licensed **GPL-3.0-or-later** (see `LICENSE`). It also
**vendors** upstream source code and **redistributes or fetches** third-party model
weights. Those carry their own terms, which are not superseded by this project's
licence.

Roughly 69% of `src/pysen2sem` (about 35,600 of 51,300 lines, across `modules/`
and `trackers/`) is vendored upstream code. Only one vendored component currently
ships its upstream licence text (`src/pysen2sem/modules/SegFace/LICENSE`).

> **Status: incomplete.** Rows marked **VERIFY** have not been confirmed against the
> upstream licence and must be resolved before any redistribution, PyPI release, or
> journal submission that claims a GPL-3.0 licence for the whole work. Do not treat
> a blank or VERIFY row as permission.

## Runtime dependency requiring attention

| Component | Licence | Why it matters |
|---|---|---|
| `mediapipe`, `onnxruntime`, `safetensors` (optional `face` extra) | Apache-2.0 / MIT / Apache-2.0 | Permissive and GPL-3.0-compatible; installed only with `pysen2sem[face]`. |
| `ultralytics` (YOLO/RT-DETR backends) | **AGPL-3.0** | AGPL-3.0 is *stronger* copyleft than GPL-3.0. A hard dependency on it constrains how PySen2Sem may be distributed and, in particular, how it may be offered as a network service. **Reconcile the project licence with this, or make the ultralytics-backed backends optional.** |

## Vendored source code (`src/pysen2sem/modules/`)

| Component | Upstream | Licence | Notes |
|---|---|---|---|
| `DepthAnythingV2/dinov2*` | Meta Platforms (DINOv2) | **Apache-2.0** (confirmed) | Copyright and licence header present in `dinov2.py:1-4`. Upstream `LICENSE` file is *not* vendored — add it. |
| `SegFace` | Narayan et al., 2024 | **MIT** (confirmed) | `LICENSE` present in the directory; header at `inference.py:3-4`. |
| `Sapiens` | Meta Platforms | **VERIFY** | No licence or copyright text vendored at all. Sapiens weights and code have their own terms; confirm before redistributing. |
| `ViTPose` | ViTPose authors / `JunkyByte/easy_ViTPose` | **VERIFY** | No vendored licence text. |
| `MotionBERT` | Zhu et al. | **VERIFY** | `utils/utils_smpl.py:2` states the SMPL body-model terms must be adhered to separately — SMPL is **not** free for commercial use. |
| `DDHPose` | DDHPose authors | **VERIFY** | `common/` contains VideoPose3D-derived files; VideoPose3D is CC-BY-NC-4.0 (non-commercial) upstream — confirm. |
| `_3DCPNet` | This project (ICASSP 2026) | Project licence | First-party. |
| `_6DRepNet360` | 6DRepNet authors | **VERIFY** | No vendored licence text. |
| `ZipDepth` | ZipDepth authors | **VERIFY** | No vendored licence text. |
| `EmotiEffLib` | Savchenko / `sb-ai-lab/EmotiEffLib` | **Apache-2.0** (confirmed) | Re-implements the library's ONNX preprocessing and class order; no upstream code copied verbatim. `LICENSE` vendored in the directory. |
| `Gaze` | hysts / `pytorch_mpiigaze_demo` (ptgaze) | **MIT** (confirmed) | `face_model.py` (3D face template) and the network definitions in `networks.py` are copied from ptgaze; `inference.py` follows its head-pose normalisation. `LICENSE` vendored in the directory. |
| `ContrastPhys` | Zhaodong Sun / `zhaodongsun/contrast-phys` | **MIT** (confirmed) | `network.py` holds the network definition of `PhysNetModel.py` (commit `eb33acf`), with the layer and parameter names unchanged. `LICENSE` vendored in the directory. No weights are distributed. |
| `Yolo` (thin wrappers) | — | Project licence | Wrappers only; the model runtime is `ultralytics` (AGPL-3.0, above). |

## Vendored source code (`src/pysen2sem/trackers/`)

| Component | Upstream | Licence | Notes |
|---|---|---|---|
| `ocsort/kalmanfilter.py` | Roger R. Labbe Jr. (`filterpy`) | **MIT** (confirmed) | Header at `kalmanfilter.py:92-94`. |
| `ocsort`, `boosttrack` | Derived from SORT (Alex Bewley) | **VERIFY** | Both state "adopted from the SORT script by Alex Bewley". SORT is GPL-3.0 upstream, which is compatible, but attribution should be explicit. |
| `bytetrack` | ByteTrack authors | **VERIFY** | MIT upstream; confirm and vendor the text. |
| `strongsort` | StrongSORT authors | **VERIFY** | Includes a bundled OSNet ReID model factory. |

## Data tables

| Component | Upstream | Licence | Notes |
|---|---|---|---|
| `pose/config.py` `FACEMESH_CONTOURS` | Google (MediaPipe `FaceLandmarksConnections`) | **Apache-2.0** (confirmed) | Landmark-id pairs for drawing the face mesh. |
| `signals/ppg/face_normalization.py` canonical face (68 points), triangle mesh (126 triangles), cheek and forehead point rules | C. Álvarez Casado (Face2PPG source, 2020) | **LGPL-3.0-or-later** (file header) | Ported by its author. Compatible with GPL-3.0-or-later. The mapping from the MediaPipe face mesh to the 68 points is new in this repository. |

## Model weights

Weights are **not** bundled in the wheel; they are downloaded on first use. Note
that *re-hosting* is itself the licence-sensitive act:

| Source | Notes |
|---|---|
| `Multimodal-Sensing-Lab/pysen2sem` (Hugging Face) | Project-hosted, SHA-256 verified. It holds weights trained in the lab and **re-hosted third-party weights**, i.e. this project redistributes them. The origin and the licence of each file are in the table below. |
| `facebook/sapiens-*`, `noahcao/sapiens-pose-coco` | Upstream Sapiens weights. **VERIFY** terms. |
| `JunkyByte/easy_ViTPose` | Upstream ViTPose weights. **VERIFY**. |
| `walterzhu/MotionBERT` | Upstream MotionBERT weights. **VERIFY**; see SMPL note above. |
| Ultralytics (COCO YOLO) | Fetched by `ultralytics` itself; AGPL-3.0 model terms apply. |
| MediaPipe Face Landmarker (`Models.Face.Landmarks`) | Google model storage, pinned `float16/1`, SHA-256 verified. **Apache-2.0** (MediaPipe model card). |
| EmotiEffLib ONNX models (`Models.Face.Expression`) | `sb-ai-lab/EmotiEffLib` at a pinned commit, SHA-256 verified. Repository Apache-2.0, but the models are trained on **AffectNet**, whose licence is **non-commercial research only**. |
| ptgaze gaze models (`Models.Face.Gaze`) | `hysts/ptgaze-*` at pinned revisions, SHA-256 verified. Repositories MIT, but the models are trained on **ETH-XGaze** (CC BY-NC-SA 4.0), **MPIIGaze** and **MPIIFaceGaze** (both CC BY-NC-SA 4.0): non-commercial. |

### Files of the project repository

The origin is the one stated by the maintainers of the repository. The licence is the
one that the publisher declares for its repository or model card, read on
31 December 2026. It does not replace the terms of the training data.

| Files | Origin | Licence at the origin |
|---|---|---|
| `best_model_3DPCNet*.pth` (4 files), `CMVS-FO-VR_epoch80.pth` | Trained in the lab | Own work |
| `yolo11m_VR_head.pt`, `yolo11m_VR_faceNeck.pt`, `yolo8m_VR_head_251029.pt`, `yolo11m_VRstudent.pt`, `yolo11l_VRstudent.pt`, `yolo11l_RLDETR_VRstudent.pt`, `yolo11x_RLDETR_VRstudent.pt` | Trained in the lab with `ultralytics` | Ultralytics states that models trained with its code are **AGPL-3.0** by default |
| `yolov11n-face.pt`, `yolov11m-face.pt`, `yolov11l-face.pt`, `yolov12l-face.pt` | `akanametov/yolo-face`, release 1.0.0 | **GPL-3.0** (repository). Trained with `ultralytics`, see the row above |
| `depth_anything_v2_vits.pth` | Depth Anything V2, identical file | **Apache-2.0** (model card) |
| `depth_anything_v2_vitb.pth`, `depth_anything_v2_vitl.pth` | Depth Anything V2, identical files | **CC-BY-NC-4.0** (model cards): non-commercial |
| `segface_swinb_celeba_512.pt` | SegFace, from `swinb_celeba_512/model_299.pt`. The hosted file is smaller than the published one | **MIT** (repository and model card) |
| `6DRepNet360_Full-Rotation_300W_LP+Panoptic.pth` | `thohemp/6DRepNet360` | **MIT** (repository) |
| `best_epoch_DDHPose.bin` | DDHPose authors (`Andyen512/DDHPose`) | **MIT** (repository) |
| `zipdepth_base.pth`, `zipdepth_base_npu.pth` | `fabiotosi92/ZipDepth` | **MIT** (repository) |

## Required actions

1. Reconcile the **ultralytics AGPL-3.0** dependency with the project's GPL-3.0 claim.
2. Vendor the upstream `LICENSE` text for every component listed above.
3. Put the table "Files of the project repository" on the card of the project weights
   repository, and state the licence of the weights trained in the lab. The **re-hosted
   Depth-Anything-V2** Base and Large weights are CC-BY-NC-4.0. The alternative is to fetch
   them from their upstream repositories.
4. Resolve the **SMPL**, **VideoPose3D**, **AffectNet** (expression weights) and
   **ETH-XGaze / MPIIGaze / MPIIFaceGaze** (gaze weights) non-commercial terms, which are incompatible with an
   unqualified "free for any use" reading of GPL-3.0.
5. Add a per-checkpoint licence column to `docs/model-zoo.md`.
6. Add the licensor copyright line that GPLv3 requires at the top of `LICENSE`.
