from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel, model_validator


class OnsetSpecData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    onsetType: Literal["none", "soft", "hard"] = "none"


class RadialSpecData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    onset: OnsetSpecData | Literal["none", "soft", "hard"] = "none"
    curvature: Literal["straight", "cw", "ccw"] = "straight"
    separationIndicator: int | None = Field(default=None, ge=0, le=3)
    lengthClass: int | None = Field(default=None, ge=1, le=4)

    @model_validator(mode="after")
    def validate_indicator_source(self) -> "RadialSpecData":
        if self.separationIndicator is None and self.lengthClass is None:
            raise ValueError("radial requires separationIndicator or legacy lengthClass")
        return self


class ClusterSpecData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    radials: list[RadialSpecData]

    @model_validator(mode="after")
    def validate_radials(self) -> "ClusterSpecData":
        if not self.radials:
            raise ValueError("cluster must contain at least one radial")
        return self


class ClusterSpecDocumentData(RootModel[list[ClusterSpecData]]):
    root: list[ClusterSpecData]

    @model_validator(mode="before")
    @classmethod
    def coerce_document(cls, value: Any) -> Any:
        if isinstance(value, dict):
            if "clusters" not in value:
                raise ValueError("cluster document object must contain 'clusters'")
            return value["clusters"]
        return value
