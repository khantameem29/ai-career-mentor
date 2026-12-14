"""Pydantic models: LLM structured outputs and the public API response."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ExperienceLevel = Literal["student", "fresher", "junior", "mid", "senior"]


# ---- LLM structured outputs -------------------------------------------------

class CandidateProfile(BaseModel):
    """What the profile-analysis step extracts from a resume or profile text."""

    name: str | None = Field(None, description="Candidate's name if clearly stated, else null")
    headline: str = Field(description="One-line professional summary of the candidate")
    experience_level: ExperienceLevel
    years_experience: float = Field(ge=0, description="Total professional experience in years, internships count")
    skills: list[str] = Field(description="Technical skills, tools and frameworks the candidate has used")
    highlights: list[str] = Field(default_factory=list, description="Up to 3 strongest achievements or projects")


class WeekPlan(BaseModel):
    week: int
    focus: str
    skills: list[str] = Field(default_factory=list)
    tasks: list[str]


class ProjectSuggestion(BaseModel):
    title: str
    description: str
    skills: list[str]


class LearningPlan(BaseModel):
    summary: str = Field(description="2-3 sentence personalised assessment, addressed to the candidate")
    weeks: list[WeekPlan]
    projects: list[ProjectSuggestion]
    interview_tips: list[str]


# ---- API response -----------------------------------------------------------

class RoleCandidate(BaseModel):
    id: str
    title: str
    confidence: float


class Link(BaseModel):
    title: str
    url: str


class SkillResource(BaseModel):
    skill: str
    why: str
    practice: str
    links: list[Link]


class TraceStep(BaseModel):
    node: str
    ms: int
    detail: str


class AnalysisResult(BaseModel):
    mode: Literal["gemini", "offline"]
    target_role: str
    matched_role: RoleCandidate
    alternative_roles: list[RoleCandidate]
    profile: CandidateProfile
    match_score: int
    matched_skills: list[str]
    missing_core: list[str]
    missing_nice: list[str]
    extra_skills: list[str]
    plan: LearningPlan
    resources: list[SkillResource]
    trace: list[TraceStep]
