"""Parse the markdown knowledge base into structured role profiles and learning resources."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

KB_DIR = Path(__file__).parent / "knowledge_base"

_SKILL_BULLET = re.compile(r"^-\s+\*\*(.+?)\*\*\s+[—-]\s+(.*)$")
_PROJECT_BULLET = re.compile(r"^-\s+\*\*(.+?)\*\*\s+[—-]\s+(.*?)\s*Skills:\s*(.+)$")
_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")


@dataclass
class ProjectIdea:
    title: str
    description: str
    skills: list[str]


@dataclass
class RoleProfile:
    id: str
    title: str
    aliases: list[str]
    sections: dict[str, str]
    core: list[str] = field(default_factory=list)
    nice: list[str] = field(default_factory=list)
    projects: list[ProjectIdea] = field(default_factory=list)

    def bullets(self, section: str) -> list[str]:
        text = self.sections.get(section, "")
        return [line[2:].strip() for line in text.splitlines() if line.startswith("- ")]


@dataclass
class Resource:
    skill: str
    why: str
    links: list[tuple[str, str]]
    practice: str
    text: str


def split_sections(markdown: str) -> tuple[str, dict[str, str]]:
    """Return (H1 title, {H2 heading: body})."""
    title = ""
    sections: dict[str, str] = {}
    current: str | None = None
    for line in markdown.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            current = line[3:].strip()
            sections[current] = ""
        elif current is not None:
            sections[current] += line + "\n"
    return title, {k: v.strip() for k, v in sections.items()}


def parse_role(path: Path) -> RoleProfile:
    title, sections = split_sections(path.read_text(encoding="utf-8"))
    aliases: list[str] = []
    for line in sections.get("Overview", "").splitlines():
        if line.lower().startswith("also known as:"):
            aliases = [a.strip(" .") for a in line.split(":", 1)[1].split(",") if a.strip(" .")]

    def skill_names(section: str) -> list[str]:
        names = []
        for line in sections.get(section, "").splitlines():
            m = _SKILL_BULLET.match(line.strip())
            if m:
                names.append(m.group(1).strip())
        return names

    projects = []
    for line in sections.get("Portfolio Project Ideas", "").splitlines():
        m = _PROJECT_BULLET.match(line.strip())
        if m:
            skills = [s.strip() for s in m.group(3).split(",") if s.strip()]
            desc = m.group(2).strip()
            projects.append(ProjectIdea(m.group(1).strip(), desc[:1].upper() + desc[1:], skills))

    return RoleProfile(
        id=path.stem,
        title=title,
        aliases=aliases,
        sections=sections,
        core=skill_names("Core Skills"),
        nice=skill_names("Nice-to-have Skills"),
        projects=projects,
    )


def parse_resources(path: Path) -> dict[str, Resource]:
    _, sections = split_sections(path.read_text(encoding="utf-8"))
    resources: dict[str, Resource] = {}
    for skill, body in sections.items():
        why = practice = ""
        for line in body.splitlines():
            if line.startswith("Why:"):
                why = line[4:].strip()
            elif line.startswith("Practice:"):
                practice = line[9:].strip()
        resources[skill] = Resource(skill, why, _LINK.findall(body), practice, body)
    return resources


def load_roles(kb_dir: Path = KB_DIR) -> dict[str, RoleProfile]:
    return {p.stem: parse_role(p) for p in sorted((kb_dir / "roles").glob("*.md"))}


def load_resources(kb_dir: Path = KB_DIR) -> dict[str, Resource]:
    return parse_resources(kb_dir / "resources.md")
