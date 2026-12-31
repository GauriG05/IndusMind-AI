
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RootResponse(BaseModel):
    message: str
    docs: str


class LivenessResponse(BaseModel):
    status: str
    message: str


class HealthCheckItem(BaseModel):
    status: str
    detail: str | None = None
    count: int | None = None


class HealthResponse(BaseModel):
    status: str
    message: str
    liveness: str
    readiness: str
    llm_provider: str
    checks: dict[str, HealthCheckItem]


class AskRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Question about an industrial document",
    )


class SourceItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    source_id: str
    document_id: str | None = None
    document_name: str | None = None
    page_number: Any = None
    source_file: str | None = None
    chunk_ids: list[str] = Field(default_factory=list)


class CitationClaimItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    text: str
    is_abstention: bool
    cited_source_ids: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    cited_source_overlap: dict[str, float | None] = Field(default_factory=dict)
    best_lexical_match_sources: list[str] = Field(default_factory=list)
    potential_misattribution: bool = False
    unsupported_claim: bool = False
    unrelated_fault_leak: bool = False


class CitationValidationResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    status: str
    factual_verification_performed: bool
    validation_scope: str
    cited_source_ids: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    uncited_available_source_ids: list[str] = Field(default_factory=list)
    claim_count: int = 0
    cited_claim_count: int = 0
    uncited_claim_count: int = 0
    abstention_claim_count: int = 0
    abstention_with_citations_count: int = 0
    unsupported_claim_count: int = 0
    unrelated_claim_count: int = 0
    claims: list[CitationClaimItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class FaultTableFilterResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    applied: bool = False


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceItem] = Field(default_factory=list)
    cited_source_ids: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    citation_validation: CitationValidationResponse
    fault_table_filter: FaultTableFilterResponse
    generation_mode: str
    source_count: int
    chunk_count: int
    provider: str
    model: str
