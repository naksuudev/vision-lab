import math
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: Literal["yolo11n", "yolo11s", "yolov8s-worldv2"] = "yolo11n"
    confidence: float = Field(default=0.25, ge=0.01, le=1)
    size: Literal[320, 640, 960] = 640
    device: Literal["auto", "cpu", "cuda"] = "auto"
    prompts: list[str] = Field(default_factory=list, max_length=20)
    line: float = Field(default=0.5, ge=0.05, le=0.95)

    @model_validator(mode="after")
    def check_prompts(self):
        self.prompts = list(dict.fromkeys(p.strip() for p in self.prompts if p.strip()))
        if any(len(p) > 100 for p in self.prompts):
            raise ValueError("Each description must be 100 characters or fewer")
        if self.model.endswith("worldv2") and not self.prompts:
            raise ValueError("Open-vocabulary mode requires at least one description")
        if not self.model.endswith("worldv2") and self.prompts:
            raise ValueError("Custom descriptions require the open-vocabulary model")
        return self


class FrameRequest(BaseModel):
    image: str = Field(max_length=14_000_000)
    timestamp: float = Field(ge=0, allow_inf_nan=False)
    options: Options = Field(default_factory=Options)


class Annotation(BaseModel):
    label: str = Field(min_length=1, max_length=100)
    box: tuple[float, float, float, float]
    confidence: float = Field(default=1, ge=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def valid_box(self):
        x1, y1, x2, y2 = self.box
        if (
            not all(math.isfinite(v) and v >= 0 for v in self.box)
            or x2 <= x1
            or y2 <= y1
        ):
            raise ValueError(
                "Boxes must be finite nonnegative xyxy coordinates with positive area"
            )
        return self


class LabeledImage(BaseModel):
    image_id: str = Field(min_length=1)
    ground_truth: list[Annotation] = Field(max_length=500)
    predictions: list[Annotation] = Field(max_length=500)


class EvaluationRequest(BaseModel):
    images: list[LabeledImage] = Field(min_length=1, max_length=1000)
    iou_threshold: float = Field(default=0.5, gt=0, le=1)
    confidence_threshold: float = Field(default=0.25, ge=0, le=1)

    @model_validator(mode="after")
    def unique_ids(self):
        ids = [i.image_id for i in self.images]
        if len(ids) != len(set(ids)):
            raise ValueError("image_id values must be unique")
        if sum(len(i.ground_truth) + len(i.predictions) for i in self.images) > 20000:
            raise ValueError("Evaluation is limited to 20,000 boxes per request")
        return self
