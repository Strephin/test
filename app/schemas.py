"""
Pydantic models that define the API contract.
This is the part your fullstack developer cares about most — these
shapes are exactly what the frontend sends and receives.
"""
from typing import List

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Free-text query")
    top_k: int = Field(5, ge=1, le=50, description="How many results to return")


class SearchResult(BaseModel):
    id: int
    title: str
    category: str
    snippet: str
    score: float


class SearchResponse(BaseModel):
    query: str
    count: int
    results: List[SearchResult]
