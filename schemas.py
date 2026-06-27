from dataclasses import dataclass, field
from typing import List, Dict
from typing import Optional


# ==========================================================
# CHAPTER SUMMARY
# ==========================================================

@dataclass
class ChapterSummary:

    chapter_number: int

    summary: str

    key_events: List[str] = field(default_factory=list)

    important_characters: List[str] = field(default_factory=list)

    important_locations: List[str] = field(default_factory=list)

    themes: List[str] = field(default_factory=list)

    retrieval_keywords: List[str] = field(default_factory=list)

    plot_progression: str = ""


# ==========================================================
# PLOT THREAD
# ==========================================================

@dataclass
class PlotThread:

    thread_id: str

    question: str

    answer: Optional[str]

    introduced_chapter: int

    last_referenced: int

    status: str = "active"

    resolved_chapter: Optional[int] = None

# ==========================================================
# CONFLICT
# ==========================================================

@dataclass
class Conflict:

    conflict_id: str

    description: str

    resolution: Optional[str]

    introduced_chapter: int

    last_referenced: int

    status: str = "active"

    resolved_chapter: Optional[int] = None


# ==========================================================
# ARC STATE
# ==========================================================

@dataclass
class CurrentArc:

    arc_name: str = ""

    arc_summary: str = ""

    start_chapter: int = 1

    last_updated_chapter: int = 0

    major_events: List[str] = field(default_factory=list)

    active_conflicts: List[str] = field(default_factory=list)

    resolved_conflicts: List[str] = field(default_factory=list)

    active_plot_threads: List[str] = field(default_factory=list)

    resolved_plot_threads: List[str] = field(default_factory=list)

    important_characters: List[str] = field(default_factory=list)

    important_locations: List[str] = field(default_factory=list)

    arc_themes: List[str] = field(default_factory=list)

# ==========================================================
# ARC SUMMARY
# ==========================================================

@dataclass
class ArcSummary:

    arc_number: int

    arc_name: str

    arc_summary: str

    major_events: List[str] = field(default_factory=list)

    major_characters: List[str] = field(default_factory=list)

    major_locations: List[str] = field(default_factory=list)

    major_themes: List[str] = field(default_factory=list)

    active_plot_threads: List[str] = field(default_factory=list)

# ==========================================================
# NOVEL STATE
# ==========================================================

@dataclass
class NovelState:

    novel_summary: str

    main_character: str

    major_themes: list

    major_locations: list

    major_characters: list

    major_tags: list

    core_power_system: str

    global_retrieval_keywords: list

    key_factions: list

    arc_count: int

    last_processed_chapter: int