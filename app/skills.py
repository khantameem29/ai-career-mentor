"""Canonical skill catalog and normalization.

Every skill the system reasons about has one canonical name. Role documents,
learning resources and extracted profile skills are all mapped onto these names,
so gap detection is a reliable set comparison instead of fuzzy string matching.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Skill:
    name: str
    category: str
    patterns: tuple[str, ...]
    _compiled: tuple[re.Pattern, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        compiled = tuple(re.compile(p, re.IGNORECASE) for p in self.patterns)
        object.__setattr__(self, "_compiled", compiled)

    def found_in(self, text: str) -> bool:
        return any(p.search(text) for p in self._compiled)


def _s(name: str, category: str, *patterns: str) -> Skill:
    return Skill(name, category, patterns)


CATALOG: tuple[Skill, ...] = (
    # Languages
    _s("Python", "Languages", r"\bpython(?:\s?3(?:\.\d+)?)?\b"),
    _s("Go", "Languages", r"\bgolang\b", r"(?-i:\bGo\b)(?!\s+(?:to|through|for|ahead|back|live|over)\b)"),
    _s("Java", "Languages", r"\bjava\b"),
    _s("JavaScript", "Languages", r"\bjavascript\b", r"\bes6\b"),
    _s("TypeScript", "Languages", r"\btypescript\b"),
    _s("SQL", "Languages", r"\bsql\b"),
    _s("Bash", "Languages", r"\bbash\b", r"shell scripting"),
    # Backend
    _s("REST APIs", "Backend", r"\brest(?:ful)?\s*apis?\b", r"\brestful\b"),
    _s("FastAPI", "Backend", r"\bfastapi\b"),
    _s("Django", "Backend", r"\bdjango\b"),
    _s("Flask", "Backend", r"\bflask\b"),
    _s("Node.js", "Backend", r"\bnode\.?js\b"),
    _s("Express", "Backend", r"\bexpress\.?js\b", r"(?-i:\bExpress\b)"),
    _s("Spring Boot", "Backend", r"\bspring\s*boot\b"),
    _s("gRPC", "Backend", r"\bgrpc\b"),
    _s("Microservices", "Backend", r"\bmicro-?services?\b"),
    _s("RabbitMQ", "Backend", r"\brabbitmq\b"),
    _s("Kafka", "Backend", r"\bkafka\b"),
    _s("Authentication", "Backend", r"\bjwt\b", r"\boauth\s*2?\b", r"\bauthentication\b"),
    _s("System Design", "Backend", r"system design", r"distributed systems", r"high[- ]level design"),
    # Databases
    _s("PostgreSQL", "Databases", r"\bpostgres(?:ql)?\b"),
    _s("MySQL", "Databases", r"\bmysql\b"),
    _s("MongoDB", "Databases", r"\bmongo(?:db)?\b"),
    _s("Redis", "Databases", r"\bredis\b"),
    # Frontend
    _s("HTML", "Frontend", r"\bhtml5?\b"),
    _s("CSS", "Frontend", r"\bcss3?\b"),
    _s("React", "Frontend", r"\breact(?:\.?js)?\b(?!\s+native)"),
    _s("Next.js", "Frontend", r"\bnext\.?js\b"),
    _s("Tailwind CSS", "Frontend", r"\btailwind\b"),
    # DevOps
    _s("Git", "DevOps", r"\bgit\b", r"\bgithub\b", r"\bgitlab\b"),
    _s("Docker", "DevOps", r"\bdocker\b"),
    _s("Kubernetes", "DevOps", r"\bkubernetes\b", r"\bk8s\b"),
    _s("CI/CD", "DevOps", r"\bci\s*/\s*cd\b", r"github actions", r"\bjenkins\b", r"continuous integration"),
    _s("Linux", "DevOps", r"\blinux\b", r"\bubuntu\b"),
    _s("AWS", "DevOps", r"\baws\b", r"amazon web services", r"\bec2\b"),
    _s("Terraform", "DevOps", r"\bterraform\b"),
    _s("Monitoring", "DevOps", r"\bprometheus\b", r"\bgrafana\b", r"\bobservability\b"),
    # AI / ML
    _s("Machine Learning", "AI / ML", r"machine learning", r"\bml\b"),
    _s("Deep Learning", "AI / ML", r"deep learning", r"neural networks?"),
    _s("PyTorch", "AI / ML", r"\bpytorch\b"),
    _s("TensorFlow", "AI / ML", r"\btensorflow\b", r"\bkeras\b"),
    _s("scikit-learn", "AI / ML", r"\bscikit-?learn\b", r"\bsklearn\b"),
    _s("NumPy", "AI / ML", r"\bnumpy\b"),
    _s("Pandas", "AI / ML", r"\bpandas\b"),
    _s("Statistics", "AI / ML", r"\bstatistics\b", r"\bprobability\b", r"hypothesis testing", r"\ba/b test(?:s|ing)?\b"),
    _s("NLP", "AI / ML", r"\bnlp\b", r"natural language processing"),
    _s("Computer Vision", "AI / ML", r"computer vision", r"\bopencv\b", r"\bcnns?\b"),
    _s("LLMs", "AI / ML", r"\bllms?\b", r"large language models?", r"generative ai", r"\bgen\s?ai\b",
       r"\bgemini\b", r"\bgpt-?\d*\b", r"\bclaude\b"),
    _s("Prompt Engineering", "AI / ML", r"prompt engineering", r"\bprompting\b"),
    _s("RAG", "AI / ML", r"\brag\b", r"retrieval[- ]augmented"),
    _s("LangChain", "AI / ML", r"\blangchain\b"),
    _s("LangGraph", "AI / ML", r"\blanggraph\b"),
    _s("Vector Databases", "AI / ML", r"vector (?:databases?|stores?|db|search)", r"\bfaiss\b", r"\bpinecone\b",
       r"\bchroma(?:db)?\b", r"\bweaviate\b", r"\bqdrant\b", r"\bpgvector\b"),
    _s("Embeddings", "AI / ML", r"\bembeddings?\b"),
    _s("Hugging Face", "AI / ML", r"hugging\s*face", r"\btransformers\b"),
    _s("Fine-tuning", "AI / ML", r"fine-?tun(?:e|ed|ing)", r"\blora\b"),
    _s("LLM Evaluation", "AI / ML", r"llm eval(?:uation)?s?", r"\bragas\b", r"llm-as-a?-judge"),
    _s("AI Agents", "AI / ML", r"\bai agents?\b", r"\bagentic\b", r"tool[- ]calling", r"function[- ]calling",
       r"multi-agent"),
    _s("MLOps", "AI / ML", r"\bmlops\b", r"model deployment", r"model serving"),
    _s("MLflow", "AI / ML", r"\bmlflow\b"),
    _s("Data Visualization", "AI / ML", r"data visuali[sz]ation", r"\bmatplotlib\b", r"\bseaborn\b",
       r"\bpower\s*bi\b", r"\btableau\b", r"\bplotly\b"),
    # Data engineering
    _s("Apache Spark", "Data", r"\b(?:py)?spark\b"),
    _s("Apache Airflow", "Data", r"\bairflow\b"),
    _s("ETL Pipelines", "Data", r"\betl\b", r"data pipelines?"),
    _s("Data Warehousing", "Data", r"data warehous(?:e|ing)", r"\bsnowflake\b", r"\bbigquery\b", r"\bredshift\b"),
    _s("dbt", "Data", r"\bdbt\b"),
    # Mobile
    _s("Kotlin", "Mobile", r"\bkotlin\b"),
    _s("Swift", "Mobile", r"\bswift(?:ui)?\b"),
    _s("Flutter", "Mobile", r"\bflutter\b", r"\bdart\b"),
    _s("React Native", "Mobile", r"react[\s-]+native"),
    _s("Android", "Mobile", r"\bandroid\b"),
    _s("iOS", "Mobile", r"\bios\b"),
    _s("Firebase", "Mobile", r"\bfirebase\b"),
    # Security
    _s("Networking", "Security", r"\bnetworking\b", r"\btcp/ip\b", r"\bdns\b", r"\bosi model\b", r"computer networks"),
    _s("Security Fundamentals", "Security", r"cyber\s?security", r"\binfosec\b", r"information security", r"\bowasp\b",
       r"security\+"),
    _s("Penetration Testing", "Security", r"penetration testing", r"\bpen\s?test(?:ing)?\b", r"ethical hacking",
       r"\bburp\s?suite\b", r"\bmetasploit\b", r"\bnmap\b", r"\bctfs?\b"),
    _s("SIEM", "Security", r"\bsiem\b", r"\bsplunk\b", r"\bwazuh\b", r"incident response", r"\bsoc analyst\b"),
    # Quality
    _s("Test Automation", "Quality", r"test automation", r"automation testing", r"\bselenium\b", r"\bplaywright\b",
       r"\bcypress\b"),
    _s("API Testing", "Quality", r"api testing", r"\bpostman\b", r"rest[\s-]assured"),
    _s("Manual Testing", "Quality", r"manual testing", r"\btest cases?\b", r"\bbug reports?\b", r"regression testing"),
    # Design
    _s("Figma", "Design", r"\bfigma\b"),
    _s("UI/UX Design", "Design", r"\bui\s*/\s*ux\b", r"\bux design\b", r"\bui design\b", r"interaction design",
       r"visual design"),
    _s("User Research", "Design", r"user research", r"usability testing", r"user interviews?"),
    _s("Wireframing", "Design", r"wirefram(?:e|es|ing)", r"prototyp(?:e|es|ing)", r"\bmockups?\b"),
    _s("Design Systems", "Design", r"design systems?"),
    # Product & business
    _s("Excel", "Product & Business", r"\bexcel\b", r"\bspreadsheets?\b", r"\bvlookup\b", r"pivot tables?"),
    _s("Product Management", "Product & Business", r"product management", r"product manager", r"\bprds?\b",
       r"product requirements", r"product roadmaps?"),
    _s("Agile", "Product & Business", r"\bagile\b", r"\bscrum\b", r"\bkanban\b", r"\bjira\b"),
    _s("Product Analytics", "Product & Business", r"product analytics", r"\bmixpanel\b", r"\bamplitude\b",
       r"google analytics", r"\bkpis?\b", r"funnel analysis"),
    _s("Communication", "Product & Business", r"\bcommunication\b", r"stakeholder management", r"presentation skills"),
    # Fundamentals
    _s("Unit Testing", "Fundamentals", r"unit test(?:s|ing)?", r"\bpytest\b", r"\bjest\b", r"\bjunit\b", r"\btdd\b"),
    _s("Data Structures & Algorithms", "Fundamentals", r"\bdsa\b", r"data structures", r"\balgorithms\b"),
)

BY_NAME: dict[str, Skill] = {s.name.lower(): s for s in CATALOG}


def extract_skills(text: str) -> list[str]:
    """Return canonical skill names mentioned anywhere in ``text``."""
    return [s.name for s in CATALOG if s.found_in(text)]


def normalize(raw: str) -> str | None:
    """Map one free-text skill (e.g. an LLM output like 'Golang') to its canonical name."""
    raw = raw.strip()
    if not raw:
        return None
    exact = BY_NAME.get(raw.lower())
    if exact:
        return exact.name
    for skill in CATALOG:
        if skill.found_in(raw):
            return skill.name
    return None


def normalize_all(raw_skills: list[str]) -> tuple[list[str], list[str]]:
    """Split raw skills into (canonical, unrecognized), de-duplicated, order preserved."""
    canonical: list[str] = []
    unknown: list[str] = []
    for raw in raw_skills:
        name = normalize(raw)
        if name and name not in canonical:
            canonical.append(name)
        elif not name and raw.strip() and raw.strip() not in unknown:
            unknown.append(raw.strip())
    return canonical, unknown


def category_of(name: str) -> str:
    skill = BY_NAME.get(name.lower())
    return skill.category if skill else "Other"
