"""Pydantic models of selectors.

Changes in the interface of existing selectors should be reflected in this
configuration. New selectors should define their corresponding pydantic model here and
be added to ``SelectorConfig``.
"""

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, field_validator

from activelearning.selector.cost_aware_selector import CostAwareSelector
from activelearning.selector.diverse_stratified_selector import (
    DiverseStratifiedSelector,
)
from activelearning.selector.score_selector import TopKAcquisitionSelector
from activelearning.selector.selector import Selector


#: Never spend an oracle query on a candidate already queried at its own
#: fidelity. That covers two cases: one the dataset already holds a label for,
#: where the repeat would be added a second time and weighted twice by anything
#: fitted on it; and one whose query failed, which leaves no row in the dataset
#: and so would otherwise be retried at full price for the same failure. Set it
#: ``False`` only to reproduce a run made before this check existed.
_SKIP_OBSERVED = Field(default=True)


class TopKAcquisitionSelectorConfig(BaseModel):
    type: Literal["TopKAcquisitionSelector"] = "TopKAcquisitionSelector"
    num_samples: int = Field(gt=0)
    skip_observed: bool = _SKIP_OBSERVED

    def build(self) -> Selector:
        return TopKAcquisitionSelector(
            num_samples=self.num_samples,
            skip_observed=self.skip_observed,
        )


class CostAwareSelectorConfig(BaseModel):
    type: Literal["CostAwareSelector"] = "CostAwareSelector"
    skip_observed: bool = _SKIP_OBSERVED

    def build(self) -> Selector:
        return CostAwareSelector(skip_observed=self.skip_observed)


class DiverseStratifiedSelectorConfig(BaseModel):
    """Configuration for the diverse greedy plus stratified dock set.

    See :class:`~activelearning.selector.diverse_stratified_selector.DiverseStratifiedSelector`.
    """

    model_config = {"extra": "forbid"}

    type: Literal["DiverseStratifiedSelector"] = "DiverseStratifiedSelector"
    diverse_fraction: float = Field(default=0.7, gt=0.0, le=1.0)
    similarity_limit: float = Field(default=0.7, gt=0.0, le=1.0)
    band_edges: list[float] = Field(default=[1.0, 2.0, 3.0], min_length=1)
    seed: int = Field(default=42, ge=0)
    skip_observed: bool = _SKIP_OBSERVED

    @field_validator("band_edges")
    @classmethod
    def _increasing(cls, edges: list[float]) -> list[float]:
        if any(not low < high for low, high in zip(edges, edges[1:])):
            raise ValueError("band_edges must be increasing.")
        return edges

    def build(self) -> Selector:
        return DiverseStratifiedSelector(**self.model_dump(exclude={"type"}))


SelectorConfig = Annotated[
    Union[
        TopKAcquisitionSelectorConfig,
        CostAwareSelectorConfig,
        DiverseStratifiedSelectorConfig,
    ],
    Field(discriminator="type"),
]
