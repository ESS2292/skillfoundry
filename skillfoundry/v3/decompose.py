"""U01: Intelligent task decomposition, short-token preservation, constraint checking, triviality & ambiguity detection."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

_CAP_TOKEN_RE = re.compile(r"(?:[a-z0-9]+(?:\+\+|#)|\.[a-z0-9]{2,}|[a-z0-9]{2,})")

_STOP_WORDS = frozenset(
    {
        "to", "in", "on", "at", "by", "of", "or", "an", "as", "is", "it", "be",
        "do", "if", "so", "no", "up", "we", "he", "me", "my", "us", "am",
        "the", "and", "for", "with", "that", "this", "these", "those", "from",
        "into", "must", "should", "need", "needs", "use", "using", "used", "can",
        "will", "would", "could", "are", "was", "were", "all", "any", "not", "but",
        "have", "has", "had", "our", "your", "their", "its", "then", "first",
        "based", "work", "follow", "results", "actual", "supplied", "without",
        "before", "after", "during", "around", "against", "across", "about",
    }
)

_NUM_WORD = (
    r"(?:\d+(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)"
)

# Elementary direct questions & micro-operations that require zero domain skills
_TRIVIAL_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)^(?:hello|hi|hey|thanks|thank\s+you|ping|status|echo|pwd|ls|dir|date)\b"),
    re.compile(rf"(?i)^is\s+{_NUM_WORD}\s+(?:even|odd|prime|positive|negative|divisible|a\s+multiple|greater|less|larger|smaller|equal)\b"),
    re.compile(rf"(?i)^what\s+is\s+{_NUM_WORD}\s*(?:\+|-|\*|/|plus|minus|times|multiplied\s+by|divided\s+by)\s*{_NUM_WORD}"),
    re.compile(rf"(?i)^(?:add|subtract|multiply|divide|sum)\s+{_NUM_WORD}\s+(?:and|from|by|to|with)\s+{_NUM_WORD}"),
    re.compile(rf"(?i)^(?:round\s+{_NUM_WORD}\s+to\b|return\s+the\s+(?:square|cube)\s+of\s+{_NUM_WORD}|half\s+of\s+{_NUM_WORD}|double\s+{_NUM_WORD}|triple\s+{_NUM_WORD})"),
    re.compile(r"(?i)^which\s+(?:number|integer|numeral)\s+(?:is\s+(?:between|larger|smaller|greater|less)|represents)\b"),
    re.compile(r"(?i)^which\s+(?:weighs|is)\s+(?:more|heavier|lighter|longer|shorter|taller|faster)\b"),
    re.compile(r"(?i)^how\s+many\s+(?:minutes|seconds|hours|days|weeks|months|inches|feet|meters|cm|mm|grams|kg|sides|corners|letters|vowels|consonants|words|coins)\b"),
    re.compile(r"(?i)^(?:what|give|return|name|pick|find)\s+(?:is\s+)?the\s+(?:first|second|third|fourth|fifth|final|last|middle|initial)\s+(?:letter|letters|character|word|item|month|day)\b"),
    re.compile(r"(?i)^(?:alphabetize|reverse\s+the\s+(?:words|letters|characters|string)|uppercase|lowercase|capitalize|count\s+the\s+(?:words|letters|vowels))\b"),
    re.compile(r"(?i)^(?:list|sort|put|arrange|order)\s+(?:[a-z0-9.]+\s*(?:,\s*|\s+and\s+)){1,5}[a-z0-9.]+\s+(?:in\s+)?(?:ascending|descending|numerically|alphabetically|chronologically|weekday\s+order|increasing\s+size|decreasing\s+size)\b"),
    re.compile(r"(?i)^(?:copy\s+the\s+text\s+between\s+brackets\s+in|extract\s+(?:only\s+)?the\s+(?:number|extension|word|digits|domain)\s+from|what\s+follows\s+[“\"'][^”\"']+[”\"']\s+in|which\s+color\s+appears\s+in)\b"),
    re.compile(r"(?i)^(?:translate\s+[“\"']?[\w\s]{1,22}[”\"']?\s+(?:to|into)\s+[A-Z][a-z]+\.?$|how\s+do\s+i\s+say\s+[\w\s]{1,22}\s+in\s+[A-Z][a-z]+\??$|(?:give|what\s+is)\s+the\s+[A-Z][a-z]+\s+(?:word\s+)?for\s+[\w\s]{1,18}[\.\?]?$)"),
    re.compile(r"(?i)^which\s+sorts\s+(?:first|last)\b"),
    re.compile(r"(?i)^what\s+does\s+the\s+[a-z]+\s+word\s+.+\s+mean\b"),
    re.compile(r"(?i)^what\s+is\s+the\s+(?:capital|chemical\s+symbol|main\s+language|currency|freezing\s+point|boiling\s+point|opposite|plural|past\s+tense|largest\s+planet|smallest\s+planet)\b"),
    re.compile(r"(?i)^what\s+is\s+the\s+main\s+language\s+spoken\s+in\b"),
    re.compile(r"(?i)^(?:name\s+the\s+(?:planet|continent|ocean|first\s+month|last\s+month|days\s+of)|which\s+ocean\s+lies)\b"),
    re.compile(r"(?i)^what\s+shape\s+has\s+(?:three|four|five|six|seven|eight|3|4|5|6|7|8)\s+sides\b"),
    re.compile(r"(?i)^is\s+(?:every\s+)?(?:square|rectangle|triangle|circle|monday|tuesday|wednesday|thursday|friday|saturday|sunday|autumn|winter|spring|summer|january|february|march|april|may|june|july|august|september|october|november|december)\s+(?:a|an|before|after)\b"),
    re.compile(rf"(?i)^if\s+(?:all\s+\w+\s+are\s+\w+\s+and\s+\w+\s+is\s+a\b|{_NUM_WORD}\s+\w+\s+cost\s+{_NUM_WORD}\b)"),
    re.compile(r"(?i)^(?:convert|change)\s+\d+(?:\.\d+)?\s*[a-z°%]+\s+(?:to|into|in)\s+[a-z°%]+\s*[\.\?]?$"),
    re.compile(rf"(?i)^how\s+many\s+[a-z]+\s+(?:are\s+)?(?:in|make)\s+{_NUM_WORD}\s+[a-z]+\s*[\.\?]?$"),
    re.compile(r"(?i)^(?:what\s+day\s+of\s+the\s+week\s+(?:is|was)|is\s+\d{4}\s+a\s+leap\s+year|how\s+many\s+(?:days|hours|minutes|seconds|months|weeks)\s+(?:are\s+there\s+)?(?:between|in\s+a\b))"),
    re.compile(r"(?i)^(?:convert|format|change|turn)\s+[“\"'][^”\"']{1,50}[”\"']\s+(?:to|into|as)\s+(?:camel\s*case|snake[_\s-]*case|kebab[_\s-]*case|title\s*case|upper\s*case|lower\s*case|pascal\s*case)\.?$"),
    re.compile(r"(?i)^(?:how\s+do\s+(?:you|i)\s+spell\b|what\s+does\s+(?:the\s+acronym\s+)?[A-Z0-9]{2,8}\s+stand\s+for\b|(?:give|what\s+is)\s+an?\s+(?:synonym|antonym)\s+(?:for|of)\s+\w+[\.\?]?$)"),
)

# Missing-input, conflicting, or underspecified/ambiguous requests requiring user clarification
_MISSING_ATTACHMENT_RE = re.compile(
    r"(?i)\b(?:no\s+attachment\s+here|nothing\s+is\s+attached|without\s+attaching|forgot\s+to\s+(?:attach|include|paste|upload)|"
    r"missing\s+(?:attachment|file|input|context|transcript|dataset)|no\s+(?:file|data|text|input|document|snippet)\s+(?:is\s+)?(?:attached|provided|included|pasted|supplied)|"
    r"not\s+(?:provided|attached|pasted|included|uploaded|shared)\s+yet|haven['\u2019]t\s+(?:attached|pasted|uploaded|shared|included)|"
    r"will\s+(?:attach|paste|send|upload|share)\s+(?:it\s+)?later|"
    r"we\s+(?:discussed|talked\s+about|covered|agreed\s+on)\s+(?:somewhere\s+else|earlier|yesterday|last\s+week|on\s+the\s+call|in\s+the\s+meeting|in\s+slack)|"
    r"from\s+(?:the\s+other|our\s+last|yesterday['\u2019]s|our\s+previous)\s+(?:chat|thread|conversation|session|meeting|call))\b"
)
_CONFLICTING_DIRECTIVE_RE = re.compile(
    r"(?i)\b(?:without\s+changing\s+(?:anything|any\s+text|any\s+code)[, ]+\s*(?:rewrite|redesign|refactor|overhaul|replace)|"
    r"keep\s+it\s+under\s+(?:ten|10|five|5|twenty|20)\s+words\s+(?:and|while)\s+includ(?:e|ing)\s+every)\b"
)
_ABSTRACT_AMBIGUOUS_NOUN = (
    r"(?:architecture|system|model|compliance|performance|project|app|application|setup|workflow|code|design|"
    r"process|strategy|plan|data|briefing|quarterly\s+update|update|chart|pitch|flow|guide|announcement|"
    r"numbers(?:\s+for\s+them)?|report|deck|presentation|summary|document|doc|notes|file|page|screen|layout|"
    r"interface|form|copy|messaging|funnel|onboarding|metrics|dashboard|query|table|schema|pipeline|service|"
    r"endpoint|feature|spec|requirements|roadmap|release|launch|migration|rollout|test|tests|suite|audit|"
    r"review|checklist|proposal|template|backlog|budget|schedule|status|deliverable|issue|problem|bug|error|"
    r"results|findings|changes|options|approach)"
)
_DEICTIC_AMBIGUOUS_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)^(?:can|should|shall|may)\s+we\s+(?:proceed|continue|ship|go\s+ahead|start|deploy|merge|launch|roll\s+back|switch|migrate)\s*\??$"),
    re.compile(r"(?i)^(?:is\s+(?:this|it|that|everything)\s+(?:ready|fine|good|ok|okay|safe|done|compliant)|are\s+we\s+(?:covered|ready|good|set|on\s+track|aligned)|do\s+we\s+have\s+a\s+(?:backup|rollback|fallback)\s+plan|where\s+should\s+(?:we|i)\s+put\s+(?:this|it|that)|why\s+does\s+(?:it|this|that)\s+(?:look|seem|feel|act|behave)\s+\w+|we\s+lost\s+(?:traffic|users|conversions|signups)|our\s+(?:pipeline|build|system|service|job|deploy|app|site|query|test)\s+is\s+(?:stuck|down|slow|broken|failing|flaky))\s*[\.\?]?$"),
    re.compile(r"(?i)^(?:the\s+)?(?:latest|recent|last|new)\s+(?:change|update|release|tweak|edit|deploy|commit)s?\s+(?:made\s+(?:things|it)\s+worse|broke\s+(?:it|things|something))\.?$"),
    re.compile(r"(?i)^(?:check|see|find\s+out|look\s+into|tell\s+me|figure\s+out)\s+(?:why\s+(?:it|that|this)\s+(?:failed|broke|stopped|crashed|slowed\s+down)|what\s+went\s+wrong|what\s+happened)\s*[\.\?]?$"),
    re.compile(r"(?i)^(?:give|make|send|prepare|create)\s+(?:me\s+|us\s+)?a\s+(?:clean|fresh|better|nice|polished|shorter|final|updated)\s+(?:copy|version|draft)\s*(?:of\s+(?:this|that|it))?\.?$"),
    re.compile(r"(?i)^(?:can\s+you\s+|could\s+you\s+|please\s+)?(?:update|fix|change|edit|revise|redo|clean\s+up|handle|process|finish|polish|review|check|take\s+a\s+look\s+at)\s+(?:that|this|it|them|these|those|the\s+other|the\s+rest|the\s+same)\s*(?:one|ones|thing|things|part|parts|item|items|section)?\s*[\.\?]?$"),
    re.compile(r"(?i)^compare\s+(?:it|this|that|them|these)\s+(?:with|to|against)\s+the\s+(?:other|previous|old|prior|earlier|last)\s+(?:version|one|draft|run|option)s?\.?$"),
    re.compile(r"(?i)^(?:turn|convert|make)\s+(?:these|this|the|my|our)\s+\w+\s+into\s+something\s+(?:polished|nice|presentable|better|clean|useful|shareable|ready|executive|clear)\.?$"),
    re.compile(r"(?i)^(?:prepare|draft|put\s+together|make|create|write|build)\s+(?:something\s+(?:polished|clean|nice|for\s+tomorrow|for\s+the\s+team|for\s+the\s+meeting|for\s+leadership|for\s+the\s+board|for\s+the\s+client)|a\s+deliverable(?:\s+from\s+these\s+notes)?)\.?$"),
    re.compile(rf"(?i)^(?:can\s+we\s+|could\s+we\s+|should\s+we\s+|help\s+(?:(?:me|us)\s+)?with\s+|help\s+(?:me|us)\s+|please\s+)?(?:improve|fix|redesign|rework|upgrade|modernize|optimize|review|check|audit|prepare|draft|write|export|package|summarize|update|clean\s+up|polish|simplify|refactor|test|validate|analyze|plan|scope|format)?\s*(?:a\s+|an\s+|the\s+|this\s+|that\s+|my\s+|our\s+|these\s+)?{_ABSTRACT_AMBIGUOUS_NOUN}\s*[\.\?]?$"),
    re.compile(rf"(?i)^(?:make|get)\s+(?:it|this|that|things|everything|(?:this|the|our|my)\s+{_ABSTRACT_AMBIGUOUS_NOUN})\s+(?:work\s+|look\s+|run\s+|feel\s+)?(?:faster|better|cleaner|clearer|simpler|shorter|stronger|nicer|ready|compliant|working|polished)\s*[\.\?]?$"),
    re.compile(r"(?i)^(?:which|what)\s+(?:option|approach|direction|version|tool|format|strategy|plan)\s+should\s+(?:we|i)\s+(?:pick|choose|use|go\s+with|take)\s*\??$"),
    re.compile(r"(?i)^(?:do|run|handle|take)\s+the\s+(?:next\s+step|usual|same\s+thing(?:\s+again)?)\s*[\.\?]?$"),
)

# Sequential multi-step clause splitters
_SEQUENTIAL_SPLIT_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\bFirst,\s*(.+?)\.?\s+Then,\s*(?:using\s+those\s+results,\s*|based\s+on\s+that[^,]*,\s*)?(.+)$"),
    re.compile(r"(?i)^(.+?)\.\s+(?:Based\s+on\s+that\s+work|As\s+a\s+follow-up|Using\s+those\s+results|Next|After\s+that),\s*(.+)$"),
    re.compile(r"(?i)^(.+?)(?:,\s*|\s+and\s+)then\s+(.+)$"),
    re.compile(r"(?i)^(.+?)\s+before\s+((?:correcting|documenting|implementing|writing|building|creating|designing|packaging|converting|adapting|modeling|drawing|drafting)\s+.+)$"),
    re.compile(
        r"(?i)^((?:Audit|Identify|Find|Extract|Map|Choose|Define|Design|Plan|Specify|Check|Score|Write|Trace|Critique|Explore|Set)\s+.+?)\s+and\s+"
        r"((?:implement|convert|adapt|write|create|build|specify|model|reconcile|put\s+the\s+winner|encode\s+the|design\s+an?\s+|narrow\s+the|use\s+(?:those|the)\s+|hand\s+the\s+|inspect\s+its\s+|document\s+its\s+)\s*.+)$"
    ),
)

_LIVE_NETWORK_RE = re.compile(
    r"(?i)\b(?:public\s+website|app\s+store\s+listing|public\s+plugin\s+catalog|organizer['\u2019]s\s+website|"
    r"vendor\s+sites|no\s+stored\s+copy|no\s+local\s+snapshot|without\s+cached\s+data|live\s+[a-z]+\s+retrieval|"
    r"today['\u2019]s\s+public|download\s+.+\s+from\s+.+\s+website|current\s+storefront|fresh\s+prices|live\s+schedule|remote\s+style\s+guide)\b"
)


_SINGULAR_S_EXCEPTIONS = frozenset(
    {
        "this", "thus", "plus", "less", "pass", "loss", "mass", "boss", "cross", "class",
        "glass", "grass", "press", "dress", "guess", "news", "lens", "mars", "ours", "hers",
        "does", "goes", "was", "has", "yes", "gas", "bus", "axis", "basis", "bias", "alias",
        "canvas", "atlas", "chaos", "cosmos", "status", "focus", "corpus", "census", "radius",
        "virus", "nexus", "series", "species", "analysis", "synthesis", "thesis", "hypothesis",
        "crisis", "diagnosis", "synopsis", "consensus", "syllabus", "calculus", "stimulus",
        "analytics", "statistics", "diagnostics", "logistics", "economics", "ergonomics",
        "mathematics", "physics", "graphics", "semantics", "heuristics", "ethics", "politics",
        "nextjs", "reactjs", "vuejs", "nodejs", "threejs", "chartjs", "expressjs", "nestjs",
        "nuxtjs", "postgres", "redis", "kubernetes", "k8s", "aws", "gcs", "rds", "eks", "ecs",
        "dns", "cors", "https", "tls", "mls", "hls", "saas", "paas", "iaas", "macos", "ios",
        "centos", "devops", "mlops", "finops", "gitops", "secops", "cypress", "vitest",
        "pandas", "polars", "keras", "axios", "jenkins", "prometheus", "serverless", "wordpress",
        "tlaplus", "slides",
    }
)


def _normalize_capability_token(clean: str) -> str:
    if not clean or clean in _SINGULAR_S_EXCEPTIONS:
        return clean
    if len(clean) >= 5 and clean.endswith("ies"):
        return clean[:-3] + "y"
    if (
        len(clean) >= 4
        and clean.endswith("s")
        and not clean.endswith(("ss", "ous", "us", "is", "as", "os"))
    ):
        return clean[:-1]
    return clean


def extract_capability_tokens(text: str) -> List[str]:
    """Preserve short domain tokens (UI, QA, AI, C#, CSV, SQL, GA4, RTL, PDF, etc.) while filtering filler stopwords."""
    raw = _CAP_TOKEN_RE.findall((text or "").lower())
    out: List[str] = []
    for tok in raw:
        if tok in _STOP_WORDS:
            continue
        clean = _normalize_capability_token(tok.lstrip("."))
        if clean and clean not in out:
            out.append(clean)
    return out


def is_trivial_direct_task(intent: str, has_requirements: bool = False) -> bool:
    if has_requirements:
        return False
    clean = " ".join((intent or "").strip().split())
    if not clean:
        return True
    for pat in _TRIVIAL_PATTERNS:
        if pat.search(clean):
            return True
    return False


def detect_ambiguity(intent: str, has_requirements: bool = False) -> Optional[str]:
    """Return a concise clarification reason when a request is critically underspecified or missing referenced input."""
    clean = " ".join((intent or "").strip().split())
    if not clean:
        return "empty_intent"
    if _MISSING_ATTACHMENT_RE.search(clean):
        return "missing_referenced_input"
    if _CONFLICTING_DIRECTIVE_RE.search(clean):
        return "conflicting_directives"
    if has_requirements:
        return None
    for pat in _DEICTIC_AMBIGUOUS_PATTERNS:
        if pat.search(clean):
            return "underspecified_objective_or_target"
    # Catch ultra-short deictic requests where the only object is a pronoun ("Fix this.", "Review it.", "Do that.")
    words = re.findall(r"[A-Za-z0-9_+-]+", clean.lower())
    if 1 <= len(words) <= 4 and words[-1] in {"it", "this", "that", "these", "those", "one", "ones", "them"}:
        return "unresolved_pronoun_target"
    return None


def detect_tool_or_policy_block(
    intent: str,
    requirements_texts: Sequence[str],
    *,
    allowed_tools: Sequence[str] = (),
    denied_tools: Sequence[str] = (),
    offline: bool = False,
    token_budget: int = 8000,
) -> Optional[str]:
    """Check whether explicit constraints (token_budget, denied_tools, allowed_tools, offline+live-fetch) block execution."""
    if int(token_budget) <= 5:
        # No complete non-truncated skill body can fit in <= 5 tokens
        if re.search(r"(?i)\bno\s+truncation\b|\bentire\b|\bfull\b|\bcomplete\b", intent or "") or int(token_budget) <= 2:
            return "budget"

    denied = {t.strip().lower() for t in denied_tools if t and t.strip()}
    allowed = {t.strip().lower() for t in allowed_tools if t and t.strip()}
    combined = " ".join([intent or "", *requirements_texts])
    low = combined.lower()

    # 1. Offline / denied network when live remote fetch without cache is mandatory
    if ("network" in denied or (offline and "network" in denied) or (allowed and "network" not in allowed)) and _LIVE_NETWORK_RE.search(combined):
        return "denied_tool:network"
    if offline and re.search(r"(?i)\bworkspace\s+is\s+offline\s+and\s+has\s+no\s+stored\s+copy\b", combined):
        return "offline_missing_source"

    # 2. Explicit denied tools required by the task
    tool_patterns = {
        "python": re.compile(r"(?i)\b(?:requires\s+python|running\s+python|python-generated|pandas|seaborn|pytest|numpy)\b"),
        "file_read": re.compile(r"(?i)\b(?:requires\s+file_read|open\s+the\s+supplied\s+local|read\s+the\s+local\s+file)\b"),
        "file_write": re.compile(r"(?i)\b(?:requires\s+file_write|write\s+to\s+disk)\b"),
        "shell": re.compile(r"(?i)\b(?:requires\s+shell|run\s+shell\s+command|execute\s+bash)\b"),
        "bash": re.compile(r"(?i)\b(?:requires\s+bash|execute\s+bash)\b"),
        "browser": re.compile(r"(?i)\b(?:requires\s+browser|headless\s+browser|playwright)\b"),
        "docker": re.compile(r"(?i)\b(?:requires\s+docker|docker\s+container)\b"),
    }
    for dtool in sorted(denied):
        pat = tool_patterns.get(dtool)
        if pat and pat.search(combined):
            return f"denied_tool:{dtool}"
        if f"requires {dtool}" in low or f"{dtool} is denied" in low:
            return f"denied_tool:{dtool}"

    return None


@dataclass
class SubtaskSpec:
    id: str
    text: str
    required: bool = True
    output: str = ""
    depends_on: List[str] = field(default_factory=list)
    tokens: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DecomposedTask:
    intent: str
    trivial: bool
    ambiguity_reason: Optional[str]
    block_reason: Optional[str]
    mandatory_terms: List[str]
    subtasks: List[SubtaskSpec]
    multi_step: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent,
            "trivial": self.trivial,
            "ambiguity_reason": self.ambiguity_reason,
            "block_reason": self.block_reason,
            "mandatory_terms": list(self.mandatory_terms),
            "subtasks": [s.to_dict() for s in self.subtasks],
            "multi_step": self.multi_step,
        }


def _split_sequential_clauses(intent: str) -> List[str]:
    clean = " ".join((intent or "").strip().split())
    for pat in _SEQUENTIAL_SPLIT_PATTERNS:
        m = pat.search(clean)
        if m:
            c1, c2 = m.group(1).strip().rstrip(".,;"), m.group(2).strip().rstrip(".,;")
            if len(c1) >= 8 and len(c2) >= 8:
                return [c1, c2]
    return [clean] if clean else []


def decompose_task(
    intent: str,
    *,
    requirements: Optional[Sequence[Any]] = None,
    mandatory: Optional[Sequence[str]] = None,
    allowed_tools: Sequence[str] = (),
    denied_tools: Sequence[str] = (),
    offline: bool = False,
    token_budget: int = 8000,
) -> DecomposedTask:
    """Decompose an intent + structured/string requirements into ordered subtasks with dependency handoffs."""
    raw_reqs = list(requirements or [])
    mand_list = [str(m).strip() for m in (mandatory or []) if str(m).strip()]

    req_texts: List[str] = []
    structured_reqs: List[Dict[str, Any]] = []
    for idx, r in enumerate(raw_reqs):
        if isinstance(r, dict):
            txt = str(r.get("text") or "").strip()
            if txt:
                req_texts.append(txt)
                structured_reqs.append(
                    {
                        "id": str(r.get("id") or f"r{idx + 1}"),
                        "text": txt,
                        "required": bool(r.get("required", True)),
                        "needs": list(r.get("needs") or []),
                        "artifacts": list(r.get("artifacts") or []),
                    }
                )
        elif isinstance(r, str) and r.strip():
            txt = r.strip()
            req_texts.append(txt)
            structured_reqs.append(
                {
                    "id": f"r{idx + 1}",
                    "text": txt,
                    "required": True,
                    "needs": [],
                    "artifacts": [],
                }
            )

    has_reqs = bool(structured_reqs or mand_list)
    block_reason = detect_tool_or_policy_block(
        intent,
        req_texts + mand_list,
        allowed_tools=allowed_tools,
        denied_tools=denied_tools,
        offline=offline,
        token_budget=token_budget,
    )
    trivial = is_trivial_direct_task(intent, has_requirements=has_reqs) if not block_reason else False
    ambiguity = detect_ambiguity(intent, has_requirements=has_reqs) if (not block_reason and not trivial) else None

    clauses = _split_sequential_clauses(intent)
    subtasks: List[SubtaskSpec] = []

    if mand_list:
        # Map each mandatory deliverable/capability to its matching clause and infer upstream dependencies
        for idx, term in enumerate(mand_list):
            clause_txt = clauses[idx] if idx < len(clauses) else (clauses[-1] if clauses else term)
            deps: List[str] = []
            if idx > 0:
                for prev in mand_list[:idx]:
                    if re.search(rf"(?i)\b{re.escape(prev)}\b", clause_txt) or len(clauses) > 1:
                        if prev not in deps:
                            deps.append(prev)
            subtasks.append(
                SubtaskSpec(
                    id=f"r{idx + 1}",
                    text=f"{term}: {clause_txt}",
                    required=True,
                    output=term,
                    depends_on=deps,
                    tokens=extract_capability_tokens(f"{term} {clause_txt}"),
                )
            )
    elif structured_reqs:
        for idx, sr in enumerate(structured_reqs):
            if len(clauses) == len(structured_reqs):
                clause_txt = clauses[idx]
            elif idx < len(clauses):
                clause_txt = clauses[idx]
            else:
                clause_txt = intent
            combined_txt = f"{sr['text']}. {clause_txt}".strip() if clause_txt else sr["text"]
            out_art = sr["artifacts"][0] if sr["artifacts"] else sr["text"]
            deps = list(sr["needs"])
            if not deps and idx > 0 and len(structured_reqs) > 1 and len(clauses) > 1:
                deps = [structured_reqs[idx - 1]["id"]]
            subtasks.append(
                SubtaskSpec(
                    id=sr["id"],
                    text=combined_txt,
                    required=sr["required"],
                    output=out_art,
                    depends_on=deps,
                    tokens=extract_capability_tokens(combined_txt),
                )
            )
        mand_list = [s.output for s in subtasks if s.required]
    else:
        for idx, cl in enumerate(clauses):
            deps = [f"s{idx}"] if idx > 0 else []
            subtasks.append(
                SubtaskSpec(
                    id=f"s{idx + 1}",
                    text=cl,
                    required=True,
                    output=f"step_{idx + 1}",
                    depends_on=deps,
                    tokens=extract_capability_tokens(cl),
                )
            )

    multi_step = len(subtasks) >= 2
    return DecomposedTask(
        intent=intent,
        trivial=trivial,
        ambiguity_reason=ambiguity,
        block_reason=block_reason,
        mandatory_terms=mand_list,
        subtasks=subtasks,
        multi_step=multi_step,
    )
