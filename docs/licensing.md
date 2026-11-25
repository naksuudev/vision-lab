# Model and dependency licensing

Checked against upstream sources on 2026-11-25. No model weights are committed to this repository.

| Component | Upstream terms / source | Notes |
| --- | --- | --- |
| Ultralytics runtime and YOLO11 / YOLO-World integration | [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE), [Ultralytics licensing](https://www.ultralytics.com/license) | Ultralytics offers AGPL and Enterprise licensing. Review source-disclosure and network-use obligations for the actual combined application before distribution or commercial deployment. |
| CLIP | [OpenAI MIT license](https://github.com/openai/CLIP/blob/main/LICENSE); [Ultralytics compatibility fork](https://github.com/ultralytics/CLIP) | Optional dependency is pinned to the compatibility fork's commit. Review the selected revision and downloaded model terms. |
| BLIP image-captioning base | [Salesforce model card](https://huggingface.co/Salesforce/blip-image-captioning-base) | Model card declares BSD-3-Clause. Review training-data restrictions and intended use in the card. |
| PyTorch / torchvision | [PyTorch license](https://github.com/pytorch/pytorch/blob/main/LICENSE) | Upstream BSD-style terms and third-party notices apply. |
| ByteTrack | [Ultralytics implementation](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/trackers) | This app uses the implementation supplied by Ultralytics, under that package's terms. |

This document does not grant a license to third-party assets or declare the project commercially cleared. Confirm the exact weights, package versions, data, and deployment model before commercial use. No independent permissive license is added to this application by assumption.
