"""
Mini Wiki — a pure DISPLAY view of the knowledge bank + graph for an ingested novel.
No NL querying: it renders the structured data we already extracted (entity profiles, per-chapter
context/appearance/traits, titles, relationships, and each entity's event timeline).

Run:  streamlit run wiki_app.py
Pick the output dir (e.g. SummariesORV) in the sidebar.
"""
import json
import os
from pathlib import Path

import streamlit as st

from dotenv import load_dotenv
load_dotenv()

st.set_page_config(page_title="Novel Mini-Wiki", layout="wide")

TYPE_ICON = {
    "CHARACTER": "🧑", "LOCATION": "📍", "ITEM": "⚔️", "FAMILY": "👪", "FACTION": "⚑",
    "ORGANIZATION": "🏛️", "TITLE": "🏷️", "ABILITY": "✨", "CREATURE": "🐉", "DEITY": "🔱",
    "MATERIAL": "💎", "CONCEPT": "📖", "ARTIFACT": "🏺", "CLAN": "👪", "RACE": "🧬",
}


@st.cache_data(show_spinner=False)
def load_kb(output_dir: str) -> dict:
    path = Path(output_dir) / "state" / "knowledge_bank.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def get_graph():
    """Optional graph connection — the wiki works KB-only if Neo4j is down."""
    try:
        from graph_store import GraphStore
        g = GraphStore(os.getenv("NEO4J_URI", ""), os.getenv("NEO4J_USERNAME", ""),
                       os.getenv("NEO4J_PASSWORD", ""))
        return g if g.driver is not None else None
    except Exception:
        return None


def _display_name(key: str, info: dict) -> str:
    return info.get("canonical_name") or (info.get("aliases") or [key])[0] or key


def _as_list(v):
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


# ---- sidebar: pick novel + browse entities ----
st.sidebar.title("📚 Mini-Wiki")
output_dir = st.sidebar.text_input("Output dir", value=os.getenv("WIKI_OUTPUT_DIR", "SummariesORV"))
kb = load_kb(output_dir)

if not kb:
    st.warning(f"No knowledge_bank.json found in `{output_dir}/state/`. Ingest a novel first.")
    st.stop()

graph = get_graph()
st.sidebar.caption(f"{len(kb)} entities · graph {'🟢 on' if graph else '⚪ off (KB-only)'}")

types = sorted({v.get("type", "?") for v in kb.values() if isinstance(v, dict)})
chosen_types = st.sidebar.multiselect("Filter by type", types, default=[t for t in ("CHARACTER",) if t in types])
search = st.sidebar.text_input("Search name").strip().lower()

rows = []
for key, info in kb.items():
    if not isinstance(info, dict):
        continue
    t = info.get("type", "?")
    if chosen_types and t not in chosen_types:
        continue
    name = _display_name(key, info)
    hay = (name + " " + " ".join(_as_list(info.get("aliases")))).lower()
    if search and search not in hay:
        continue
    rows.append((name, key, t))
rows.sort()

st.sidebar.markdown(f"**{len(rows)} entities**")
labels = [f"{TYPE_ICON.get(t, '•')} {name}" for name, _, t in rows]
idx = st.sidebar.radio("Entity", range(len(rows)), format_func=lambda i: labels[i]) if rows else None

# ---- main: entity page ----
if idx is None:
    st.title("Mini-Wiki")
    st.info("Pick an entity from the sidebar.")
    st.stop()

name, key, etype = rows[idx]
info = kb[key]

st.title(f"{TYPE_ICON.get(etype, '•')} {name}")
st.caption(f"**{etype}**" + (f" · first seen ch{info.get('first_seen')}" if info.get("first_seen") else ""))

aliases = [a for a in _as_list(info.get("aliases")) if a.lower() != name.lower()]
if aliases:
    st.markdown("**Also known as:** " + ", ".join(f"`{a}`" for a in aliases))

c1, c2 = st.columns(2)
with c1:
    appr = _as_list(info.get("appearance"))
    if appr:
        st.subheader("Appearance")
        for a in appr:
            st.markdown(f"- {a}")
with c2:
    traits = _as_list(info.get("traits"))
    if traits:
        st.subheader("Traits")
        for tr in traits:
            st.markdown(f"- {tr}")

ctx = _as_list(info.get("context"))
if ctx:
    st.subheader("Story so far (per chapter)")
    for c in ctx:
        st.markdown(f"- {c}")

# ---- graph-backed sections ----
profile = graph.get_entity_profile(key) if graph else {"events": [], "titles": [], "relationships": []}

if profile["titles"]:
    st.subheader("🏷️ Titles")
    st.markdown(", ".join(f"`{t}`" for t in profile["titles"]))

if profile["relationships"]:
    st.subheader("🤝 Relationships")
    for r in profile["relationships"]:
        other = r.get("other", "?")
        desc = r.get("description") or ""
        st.markdown(f"- **{other}** (ch{r.get('chapter')}) — {desc}")

if profile["events"]:
    st.subheader(f"📜 Event timeline ({len(profile['events'])})")
    for ev in profile["events"]:
        desc = ev.get("description") or ev.get("type", "")
        st.markdown(f"- **Ch{ev.get('chapter')}** · _{ev.get('type')}_ — {desc}")
elif graph:
    st.caption("No events found in the graph for this entity (did you run `build_graph.py`?).")
