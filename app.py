"""
Novel Companion — the tester-facing demo. One app, two tabs:
  💬 Ask      → spoiler-aware Q&A over the novel (qa_engine: intent -> graph templates -> synthesis)
  📖 Mini-Wiki → pure-display entity browser (KB + graph)

Run:  streamlit run app.py     (pick the novel's output dir in the sidebar, e.g. SummariesORV)
"""
import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
st.set_page_config(page_title="Novel Companion", layout="wide")

TYPE_ICON = {
    "CHARACTER": "🧑", "LOCATION": "📍", "ITEM": "⚔️", "FAMILY": "👪", "FACTION": "⚑",
    "ORGANIZATION": "🏛️", "TITLE": "🏷️", "ABILITY": "✨", "CREATURE": "🐉", "DEITY": "🔱",
    "MATERIAL": "💎", "CONCEPT": "📖", "ARTIFACT": "🏺", "CLAN": "👪", "RACE": "🧬",
}


@st.cache_resource(show_spinner="Loading novel…")
def get_engine(output_dir: str):
    from qa_engine import QAEngine
    return QAEngine(output_dir)


def _as_list(v):
    return [] if v is None else (v if isinstance(v, list) else [v])


def _display_name(key, info):
    return info.get("canonical_name") or (info.get("aliases") or [key])[0] or key


# ---- sidebar ----
st.sidebar.title("📚 Novel Companion")
output_dir = st.sidebar.text_input("Novel output dir", value=os.getenv("WIKI_OUTPUT_DIR", "SummariesORV"))

try:
    eng = get_engine(output_dir)
except Exception as e:
    st.error(f"Could not load `{output_dir}`: {e}")
    st.stop()

kb = eng.kb
if not kb:
    st.warning(f"No knowledge_bank.json in `{output_dir}/state/`. Ingest a novel first.")
    st.stop()
st.sidebar.caption(f"{len(kb)} entities · graph {'🟢 on' if eng.graph_on else '⚪ off'}")

tab_ask, tab_wiki = st.tabs(["💬 Ask", "📖 Mini-Wiki"])

# ================================================================ ASK
with tab_ask:
    st.subheader("Ask about the novel")
    cmax = st.number_input("Spoiler boundary — only answer up to chapter (0 = no limit)",
                           min_value=0, value=0, step=1)
    if "chat" not in st.session_state:
        st.session_state.chat = []

    # Input pinned at the TOP of the tab. (st.chat_input does NOT pin-to-bottom inside a tab, which
    # made the box appear *between* messages — this form keeps it in a fixed position.)
    with st.form("ask_form", clear_on_submit=True):
        q = st.text_input("Your question",
                          placeholder="e.g. How did Kim Dokja and Yoo Joonghyuk's alliance come to be?")
        submitted = st.form_submit_button("Ask 💬", type="primary")
    if submitted and q.strip():
        with st.spinner("Thinking…"):
            r = eng.answer(q.strip(), chapter_max=int(cmax) if cmax else None)
        st.session_state.chat.insert(0, {  # newest first
            "q": q.strip(),
            "a": r["answer"],
            "meta": f"intent **{r['intent']}** · entities {r['entities'] or '—'} · "
                    f"spoiler≤{r['chapter_max'] or '∞'} · {r['context_lines']} facts",
        })

    # Conversation below the input, most recent at the top.
    for turn in st.session_state.chat:
        with st.chat_message("user"):
            st.markdown(turn["q"])
        with st.chat_message("assistant"):
            st.markdown(turn["a"])
            st.caption(turn["meta"])

# ================================================================ MINI-WIKI
with tab_wiki:
    types = sorted({v.get("type", "?") for v in kb.values() if isinstance(v, dict)})
    cols = st.columns([1, 2])
    with cols[0]:
        chosen = st.multiselect("Type", types, default=[t for t in ("CHARACTER",) if t in types])
        search = st.text_input("Search").strip().lower()
        rows = []
        for key, info in kb.items():
            if not isinstance(info, dict):
                continue
            t = info.get("type", "?")
            if chosen and t not in chosen:
                continue
            name = _display_name(key, info)
            hay = (name + " " + " ".join(_as_list(info.get("aliases")))).lower()
            if search and search not in hay:
                continue
            rows.append((name, key, t))
        rows.sort()
        pick = st.radio("Entity", range(len(rows)),
                        format_func=lambda i: f"{TYPE_ICON.get(rows[i][2], '•')} {rows[i][0]}") if rows else None

    with cols[1]:
        if pick is None:
            st.info("Pick an entity.")
        else:
            name, key, etype = rows[pick]
            info = kb[key]
            st.header(f"{TYPE_ICON.get(etype, '•')} {name}")
            st.caption(f"**{etype}**" + (f" · first seen ch{info.get('first_seen')}" if info.get("first_seen") else ""))
            al = [a for a in _as_list(info.get("aliases")) if a.lower() != name.lower()]
            if al:
                st.markdown("**Also known as:** " + ", ".join(f"`{a}`" for a in al))
            if _as_list(info.get("traits")):
                st.markdown("**Traits:** " + "; ".join(_as_list(info["traits"])[-4:]))
            if _as_list(info.get("appearance")):
                st.markdown("**Appearance:** " + "; ".join(_as_list(info["appearance"])))
            if _as_list(info.get("context")):
                with st.expander("Story so far", expanded=True):
                    for c in _as_list(info["context"]):
                        st.markdown(f"- {c}")

            prof = eng.graph.get_entity_profile(key) if eng.graph_on else {"events": [], "titles": [], "relationships": []}
            if prof["titles"]:
                st.markdown("**🏷️ Titles:** " + ", ".join(f"`{t}`" for t in prof["titles"]))
            if prof["relationships"]:
                st.markdown("**🤝 Relationships**")
                for rr in prof["relationships"]:
                    st.markdown(f"- **{rr.get('other')}** (ch{rr.get('chapter')}) — {rr.get('description') or ''}")
            if prof["events"]:
                with st.expander(f"📜 Event timeline ({len(prof['events'])})", expanded=False):
                    for ev in prof["events"]:
                        st.markdown(f"- **Ch{ev.get('chapter')}** · _{ev.get('type')}_ — {ev.get('description') or ''}")
