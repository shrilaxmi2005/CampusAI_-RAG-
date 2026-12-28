import time
from pathlib import Path
import pandas as pd
import streamlit as st
import psutil
from rag import (ingest_pdf, answer_question, load_index, clear_index,
                 delete_document, ollama_status, get_config, summarize_document)
from evaluator import run_evaluation, load_questions

BASE = Path(__file__).parent
st.set_page_config(page_title="CampusAI | Local Research Assistant", page_icon="🎓", layout="wide")

# Aurora-inspired visual system. The theme switch changes the full workspace palette.
if "campus_theme" not in st.session_state:
    st.session_state.campus_theme = "Dark"
theme = st.session_state.campus_theme
if theme == "Dark":
    st.markdown("""<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root{--bg:#070b19;--panel:rgba(18,25,49,.76);--panel2:#111a34;--line:rgba(151,164,255,.18);--txt:#eef2ff;--muted:#9aa8c7;--accent:#a78bfa;--cyan:#67e8f9}
    .stApp{background:radial-gradient(ellipse at 12% 0%,rgba(91,53,180,.24),transparent 34%),radial-gradient(ellipse at 88% 12%,rgba(0,174,207,.16),transparent 32%),linear-gradient(145deg,#070b19 0%,#0b1023 55%,#080d1c 100%);color:var(--txt);font-family:'DM Sans',sans-serif}
    [data-testid="stHeader"]{background:rgba(7,11,25,.65)} [data-testid="stSidebar"]{background:linear-gradient(180deg,#10152c 0%,#0b1226 100%);border-right:1px solid var(--line)}
    [data-testid="stSidebar"] *{color:#e7eaff} [data-testid="stSidebar"] .stCaption{color:#9ba8c7}
    h1,h2,h3,h4{font-family:'Space Grotesk',sans-serif!important;letter-spacing:-.035em;color:#f5f6ff}
    p,li,label,.stMarkdown{color:#dce4fa}
    [data-testid="stMetric"]{background:linear-gradient(145deg,rgba(28,37,73,.82),rgba(15,23,47,.82));border:1px solid var(--line);padding:17px 18px;border-radius:17px;box-shadow:0 12px 35px rgba(0,0,0,.16);transition:transform .22s ease,border-color .22s ease}
    [data-testid="stMetric"]:hover{transform:translateY(-3px);border-color:rgba(103,232,249,.42)}
    [data-testid="stMetricLabel"]{color:#aeb9d8!important}[data-testid="stMetricValue"]{color:#f5f7ff!important;font-family:'Space Grotesk',sans-serif}
    .hero{position:relative;overflow:hidden;padding:34px 38px;border:1px solid rgba(167,139,250,.28);border-radius:25px;background:linear-gradient(112deg,rgba(39,31,91,.94),rgba(19,42,83,.92) 55%,rgba(9,68,91,.9));box-shadow:0 22px 70px rgba(40,28,110,.22);margin:8px 0 24px;animation:heroIn .7s ease both}
    .hero:before{content:'';position:absolute;width:330px;height:330px;right:8%;top:-190px;border-radius:50%;background:rgba(103,232,249,.18);filter:blur(12px)}
    .hero-grid{position:relative;display:flex;align-items:center;justify-content:space-between;gap:24px}.hero-copy{max-width:720px}.hero-kicker{font-size:11px;font-weight:700;letter-spacing:.2em;text-transform:uppercase;color:#a5f3fc;margin-bottom:12px}.hero h1{font-size:clamp(2.2rem,4vw,3.25rem);line-height:1.05;margin:0;color:#fff}.hero p{font-size:1.02rem;color:#d7e5ff;margin:12px 0 0;max-width:650px}.hero-pill{display:inline-block;margin-top:20px;padding:8px 13px;border:1px solid rgba(165,243,252,.3);border-radius:99px;background:rgba(10,20,51,.35);font-size:12px;color:#d9fbff}.hero-art{width:190px;min-width:150px;filter:drop-shadow(0 12px 26px rgba(103,232,249,.2));animation:float 5s ease-in-out infinite}
    .source-card{padding:15px 17px;border:1px solid rgba(139,160,255,.22);border-radius:15px;margin:10px 0;background:linear-gradient(135deg,rgba(25,35,68,.88),rgba(14,25,49,.88));box-shadow:0 8px 24px rgba(0,0,0,.12)}.muted{color:#9eaccb}
    div[data-testid="stTabs"] button{border-radius:10px 10px 0 0;font-weight:600;color:#aeb9d8}div[data-testid="stTabs"] button[aria-selected="true"]{color:#c4b5fd;border-bottom:2px solid #a78bfa;background:rgba(124,92,220,.09)}
    .stButton>button,.stDownloadButton>button{border:1px solid rgba(167,139,250,.38);border-radius:11px;background:linear-gradient(110deg,#7654d8,#287f9d);color:white;font-weight:600;transition:all .2s ease;box-shadow:0 5px 18px rgba(78,62,170,.18)}.stButton>button:hover,.stDownloadButton>button:hover{border-color:#67e8f9;transform:translateY(-1px);color:white}
    .stTextInput input,.stTextArea textarea,.stSelectbox div[data-baseweb="select"],.stMultiSelect div[data-baseweb="select"],.stNumberInput input{background:rgba(13,20,42,.88)!important;color:#f3f5ff!important;border:1px solid rgba(145,160,220,.24)!important;border-radius:10px!important}
    [data-testid="stFileUploader"]{background:rgba(22,31,61,.55);border:1px dashed rgba(167,139,250,.45);border-radius:15px;padding:8px}
    [data-testid="stExpander"]{border:1px solid var(--line);border-radius:13px;background:rgba(18,25,49,.55)}
    [data-testid="stChatMessage"]{background:rgba(21,30,58,.7);border:1px solid rgba(145,160,220,.15);border-radius:15px;padding:12px 15px;margin:9px 0}
    [data-testid="stAlert"]{border-radius:12px}
    @keyframes heroIn{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:translateY(0)}}@keyframes float{0%,100%{transform:translateY(0)}50%{transform:translateY(-9px)}}
    @media(max-width:700px){.hero{padding:25px 22px}.hero-art{width:110px;min-width:100px}.hero-grid{gap:10px}.hero p{font-size:.9rem}}
    </style>""", unsafe_allow_html=True)
else:
    st.markdown("""<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root{--line:rgba(103,90,190,.17)}
    .stApp{background:radial-gradient(ellipse at 8% 0%,rgba(184,166,255,.25),transparent 35%),radial-gradient(ellipse at 92% 10%,rgba(103,232,249,.2),transparent 30%),linear-gradient(145deg,#f8f8ff,#eef3ff 58%,#f5fbff);color:#18213b;font-family:'DM Sans',sans-serif}
    [data-testid="stSidebar"]{background:linear-gradient(180deg,#f0edff,#eaf5ff);border-right:1px solid var(--line)}
    h1,h2,h3,h4{font-family:'Space Grotesk',sans-serif!important;letter-spacing:-.03em;color:#202044}p,li,label,.stMarkdown{color:#33415f}
    [data-testid="stMetric"]{background:rgba(255,255,255,.78);border:1px solid rgba(103,90,190,.16);padding:17px;border-radius:17px;box-shadow:0 12px 32px rgba(53,62,120,.07)}[data-testid="stMetricValue"]{color:#25204d!important;font-family:'Space Grotesk',sans-serif}
    .hero{position:relative;overflow:hidden;padding:34px 38px;border:1px solid rgba(123,103,220,.2);border-radius:25px;background:linear-gradient(112deg,#51418e,#3c659d 58%,#24899a);box-shadow:0 18px 48px rgba(63,74,145,.16);margin:8px 0 24px;animation:heroIn .7s ease both}.hero-grid{position:relative;display:flex;align-items:center;justify-content:space-between;gap:24px}.hero-copy{max-width:720px}.hero-kicker{font-size:11px;font-weight:700;letter-spacing:.2em;text-transform:uppercase;color:#bdf7ff;margin-bottom:12px}.hero h1{font-size:clamp(2.2rem,4vw,3.25rem);line-height:1.05;margin:0;color:#fff}.hero p{font-size:1.02rem;color:#e6f4ff;margin:12px 0 0}.hero-pill{display:inline-block;margin-top:20px;padding:8px 13px;border:1px solid rgba(255,255,255,.32);border-radius:99px;background:rgba(20,30,75,.18);font-size:12px;color:#fff}.hero-art{width:190px;min-width:150px;filter:drop-shadow(0 12px 26px rgba(20,50,100,.18));animation:float 5s ease-in-out infinite}
    .source-card{padding:15px 17px;border:1px solid #d8ddf2;border-radius:15px;margin:10px 0;background:rgba(255,255,255,.86)}.muted{color:#687594}
    div[data-testid="stTabs"] button{font-weight:600;color:#66708e}div[data-testid="stTabs"] button[aria-selected="true"]{color:#6548b8;border-bottom:2px solid #8064d6}
    .stButton>button,.stDownloadButton>button{border:1px solid #8976d6;border-radius:11px;background:linear-gradient(110deg,#7654d8,#318ca3);color:white;font-weight:600;transition:all .2s ease}.stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-1px);color:white}
    [data-testid="stExpander"]{border:1px solid #dce1f2;border-radius:13px;background:rgba(255,255,255,.55)}[data-testid="stChatMessage"]{background:rgba(255,255,255,.7);border:1px solid #e1e5f4;border-radius:15px;padding:12px 15px;margin:9px 0}
    @keyframes heroIn{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:translateY(0)}}@keyframes float{0%,100%{transform:translateY(0)}50%{transform:translateY(-9px)}}
    @media(max-width:700px){.hero{padding:25px 22px}.hero-art{width:110px;min-width:100px}.hero-grid{gap:10px}}
    </style>""", unsafe_allow_html=True)

st.markdown("""<section class="hero"><div class="hero-grid"><div class="hero-copy"><div class="hero-kicker">Your intelligent study workspace</div><h1>Meet CampusAI<span style="color:#8ff2ff">.</span></h1><p>Turn your PDFs into clear answers, useful summaries, and evidence-backed insights — all powered locally on your device.</p><span class="hero-pill">✦ Private by design &nbsp;·&nbsp; Hybrid search &nbsp;·&nbsp; Page-aware answers</span></div><svg class="hero-art" viewBox="0 0 220 190" fill="none" xmlns="http://www.w3.org/2000/svg"><circle cx="110" cy="94" r="76" fill="url(#g1)" fill-opacity=".16" stroke="#8DEBFF" stroke-opacity=".45"/><circle cx="110" cy="94" r="57" stroke="#B9A4FF" stroke-opacity=".5" stroke-dasharray="4 7"/><rect x="64" y="49" width="92" height="91" rx="22" fill="#18285B" stroke="#A99AFF" stroke-width="1.5"/><rect x="76" y="62" width="68" height="65" rx="15" fill="url(#g2)"/><path d="M91 91h38M91 103h25" stroke="#E8FBFF" stroke-width="5" stroke-linecap="round"/><circle cx="110" cy="78" r="5" fill="#8DF4FF"/><path d="M110 35v-13M171 94h17M49 94H32M110 153v13" stroke="#8DEBFF" stroke-width="3" stroke-linecap="round"/><circle cx="42" cy="47" r="5" fill="#A78BFA"/><circle cx="177" cy="143" r="4" fill="#67E8F9"/><defs><linearGradient id="g1" x1="34" y1="18" x2="190" y2="172"><stop stop-color="#A78BFA"/><stop offset="1" stop-color="#22D3EE"/></linearGradient><linearGradient id="g2" x1="76" y1="62" x2="144" y2="127"><stop stop-color="#7861D7"/><stop offset="1" stop-color="#167D9C"/></linearGradient></defs></svg></div></section>""", unsafe_allow_html=True)

idx = load_index()
documents = idx.get("documents", [])
ok, detail = ollama_status()
cfg = get_config()

with st.sidebar:
    st.header("⚙️ Workspace")
    st.segmented_control("Appearance", options=["Dark", "Light"], key="campus_theme")
    st.caption(f"LLM: `{cfg['llm_model']}`")
    st.caption(f"Embeddings: `{cfg['embedding_model']}`")
    st.caption("Retrieval: Hybrid semantic + keyword")
    if ok:
        st.success("Ollama connected")
    else:
        st.error(detail)
    st.divider()
    st.subheader("📚 Document library")
    if documents:
        for doc in documents:
            with st.container(border=True):
                st.markdown(f"**{doc['document_name']}**")
                st.caption(f"{doc['page_count']} pages · {doc['chunk_count']} passages")
                if st.button("Remove", key=f"remove_{doc['doc_id']}", use_container_width=True):
                    delete_document(doc["doc_id"])
                    st.rerun()
    else:
        st.caption("No documents indexed yet.")
    if st.button("Clear all indexed documents", use_container_width=True, disabled=not documents):
        clear_index()
        st.session_state.pop("messages", None)
        st.rerun()
    st.divider()
    st.caption("Privacy: PDFs, embeddings and prompts are processed locally through Ollama. No cloud LLM API is used.")

total_chunks = len(idx.get("chunks", []))
m1, m2, m3, m4 = st.columns(4)
m1.metric("Documents", len(documents))
m2.metric("Indexed passages", total_chunks)
m3.metric("System RAM used", f"{psutil.virtual_memory().percent}%")
m4.metric("AI runtime", "Local" if ok else "Offline")

tab_chat, tab_summary, tab_eval, tab_univ, tab_about = st.tabs([
    "💬 Ask documents", "📝 Summarize", "📊 Evaluation", "🏫 University scoring", "ℹ️ Architecture"
])

with tab_chat:
    left, right = st.columns([1, 1.65], gap="large")
    with left:
        st.subheader("Add documents")
        uploads = st.file_uploader("Upload one or more text-based PDFs", type=["pdf"], accept_multiple_files=True, key="multi_pdf")
        if uploads and st.button("Process selected PDFs", type="primary", disabled=not ok):
            progress = st.progress(0, text="Preparing document processing...")
            successes, failures = [], []
            for i, file in enumerate(uploads):
                try:
                    result = ingest_pdf(file.getvalue(), file.name)
                    successes.append(result)
                except Exception as exc:
                    failures.append(f"{file.name}: {exc}")
                progress.progress((i + 1) / len(uploads), text=f"Processed {i+1} of {len(uploads)}")
            for result in successes:
                st.success(f"{result['document_name']}: {result['pages']} pages, {result['chunks']} passages indexed.")
            for failure in failures:
                st.error(failure)
            if successes:
                st.session_state.messages = []
                st.rerun()
        st.divider()
        st.subheader("Search scope")
        doc_options = {d["doc_id"]: f"{d['document_name']} ({d['page_count']} pages)" for d in documents}
        selected_docs = st.multiselect("Search in", options=list(doc_options), format_func=lambda x: doc_options[x],
                                       default=list(doc_options), key="selected_docs")
        if not documents:
            st.info("Upload and process a PDF to enable document chat.")
        elif any(d["page_count"] < 40 for d in documents):
            st.warning("At least one indexed document is below the assignment's 40-page requirement. This is fine for testing.")

    with right:
        st.subheader("Ask CampusAI")
        if "messages" not in st.session_state:
            st.session_state.messages = []
        chat_actions = st.columns([1, 1, 2])
        with chat_actions[0]:
            if st.button("Clear chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()
        with chat_actions[1]:
            st.caption("Context-aware follow-ups enabled")
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        question = st.chat_input("Ask about your selected documents...", disabled=(not ok or not selected_docs))
        if question:
            prior_history = st.session_state.messages[-6:]
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner("Searching keywords and meaning, then generating locally..."):
                    try:
                        result = answer_question(question, conversation_history=prior_history, document_ids=selected_docs)
                        st.markdown(result["answer"])
                        st.caption(f"Response: {result['latency']:.2f}s · {len(result['sources'])} source passages")
                        with st.expander("📎 Sources and citations", expanded=True):
                            for source in result["sources"]:
                                st.markdown(f"""<div class="source-card"><b>{source['document_name']}</b> · Page {source['page']}<br><span class="muted">Hybrid score {source['score']:.4f} · Semantic {source['semantic_score']:.3f} · Keyword {source['keyword_score']:.3f}</span><br><br>{source['text'][:1100]}{'...' if len(source['text']) > 1100 else ''}</div>""", unsafe_allow_html=True)
                        st.session_state.messages.append({"role": "assistant", "content": result["answer"]})
                    except Exception as exc:
                        st.error(f"Could not answer this question: {exc}")

with tab_summary:
    st.subheader("Document summarization")
    st.write("Generate a structured summary from one or more indexed PDFs. Summaries are produced in small batches to suit local hardware.")
    if documents:
        options = {d["doc_id"]: d["document_name"] for d in documents}
        summary_docs = st.multiselect("Documents to summarize", list(options), default=list(options), format_func=lambda x: options[x], key="summary_docs")
        selected_meta = [d for d in documents if d["doc_id"] in summary_docs]
        max_pages = max([d["page_count"] for d in selected_meta], default=1)
        c1, c2 = st.columns(2)
        with c1:
            start_page = st.number_input("Start page (1 = beginning)", min_value=1, max_value=max(1, max_pages), value=1)
        with c2:
            end_page = st.number_input("End page (0 = all pages)", min_value=0, max_value=max(1, max_pages), value=0)
        if st.button("Generate summary", type="primary", disabled=(not ok or not summary_docs)):
            try:
                with st.spinner("Summarizing document passages locally... this can take a while for long PDFs."):
                    summaries = summarize_document(summary_docs, int(start_page) if int(start_page) > 1 else None,
                                                   int(end_page) if int(end_page) > 0 else None)
                for item in summaries:
                    st.markdown(f"### {item['document_name']}")
                    st.markdown(item["summary"])
                    st.download_button("Download summary", item["summary"].encode("utf-8"),
                                       f"{Path(item['document_name']).stem}_summary.txt", key=f"sum_{item['document_name']}")
            except Exception as exc:
                st.error(str(exc))
    else:
        st.info("Upload and index a PDF first.")

with tab_eval:
    st.subheader("RAG evaluation and performance")
    qpath = BASE / "evaluation" / "questions.csv"
    questions = load_questions(qpath)
    st.metric("Questions loaded", len(questions))
    st.caption("Use 10 easy, 10 hard and 5 absent questions. Customize expected keywords and expected_pages for the exact PDF.")
    if st.button("Run evaluation", type="primary", disabled=(not ok or not documents or len(questions) != 25)):
        with st.spinner("Running 25 questions. On CPU this may take several minutes..."):
            try:
                report = run_evaluation(questions, document_ids=st.session_state.get("selected_docs", [d["doc_id"] for d in documents]))
                st.success("Evaluation saved to evaluation/results.csv")
                st.dataframe(report, use_container_width=True, hide_index=True)
            except Exception as exc:
                st.error(str(exc))
    results_path = BASE / "evaluation" / "results.csv"
    if results_path.exists():
        report = pd.read_csv(results_path)
        st.markdown("#### Run overview")
        numeric_coverage = pd.to_numeric(report.get("keyword_coverage_proxy"), errors="coerce")
        avg_latency = pd.to_numeric(report.get("latency_seconds"), errors="coerce").mean()
        passed = report.get("pass_proxy_not_verified_accuracy", pd.Series(dtype=bool)).astype(str).str.lower().isin(["true", "1"]).sum()
        a, b, c = st.columns(3)
        a.metric("Keyword proxy pass count", f"{passed}/{len(report)}")
        b.metric("Average latency", f"{avg_latency:.2f}s" if pd.notna(avg_latency) else "N/A")
        c.metric("Average keyword coverage", f"{numeric_coverage.mean():.1%}" if numeric_coverage.notna().any() else "N/A")
        st.bar_chart(report.set_index("id")[["latency_seconds"]])
        if "type" in report.columns:
            st.bar_chart(report.groupby("type")["latency_seconds"].mean())
        st.warning("Keyword coverage and absent-question refusal are proxies, not verified answer accuracy or a true hallucination rate. Review each answer and fill human_review_correct. Retrieval precision/recall are calculated only when expected_pages is provided.")
        st.dataframe(report, use_container_width=True, hide_index=True)
        st.download_button("Download evaluation CSV", report.to_csv(index=False).encode("utf-8"), "campusai_evaluation_results.csv", "text/csv")
    else:
        st.info("Run the 25-question evaluation to populate this dashboard.")

with tab_univ:
    st.subheader("25 private universities — evidence-based scoring")
    st.write("Enter scores only after checking public evidence. This worksheet does not generate or invent university rankings.")
    csv_path = BASE / "data" / "universities_template.csv"
    df = pd.read_csv(csv_path)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("Download university scoring template", df.to_csv(index=False).encode(), "universities_scoring_template.csv", "text/csv")
    uploaded_csv = st.file_uploader("Upload completed university scoring CSV", type=["csv"], key="univcsv")
    if uploaded_csv:
        udf = pd.read_csv(uploaded_csv)
        score_cols = ["academic_strength_30", "research_25", "infrastructure_20", "industry_15", "ai_programs_10"]
        required = {"university", *score_cols, "source_url"}
        if required.issubset(udf.columns):
            for col in score_cols:
                udf[col] = pd.to_numeric(udf[col], errors="coerce")
            udf["total_score_100"] = udf[score_cols].sum(axis=1, min_count=len(score_cols))
            st.dataframe(udf.sort_values("total_score_100", ascending=False), use_container_width=True, hide_index=True)
            st.download_button("Download scored universities", udf.sort_values("total_score_100", ascending=False).to_csv(index=False).encode(), "university_scores.csv", "text/csv")
        else:
            st.error("CSV columns do not match the provided template.")

with tab_about:
    st.subheader("How CampusAI works")
    st.code("Multiple PDFs → page-aware extraction → overlapping chunks → Nomic embeddings + BM25 keyword ranking → Reciprocal Rank Fusion → Qwen 2.5 3B → answer with document/page citations", language="text")
    st.markdown("""
    **Implemented capabilities**
    - Multi-document local indexing with per-document deletion.
    - Hybrid retrieval combining semantic and keyword rankings.
    - Session conversation history supplied to the LLM for follow-up questions.
    - Batched document summarization.
    - Evaluation dashboard with transparent proxy metrics and optional page-ground-truth retrieval metrics.
    - Dark/light appearance switch.

    **Known limitations**
    - Scanned PDFs need OCR; selectable text is required.
    - Tables and complex layouts may extract imperfectly.
    - Page citations identify retrieved passages; verify that each citation supports the answer.
    - Conversation memory is limited to recent messages in the current Streamlit session.
    - Summary quality depends on the small local model and should be reviewed.
    """)
    st.markdown("**Assignment checklist**")
    st.markdown("- [ ] Public PDF with at least 40 pages\n- [ ] Exactly 25 questions: 10 easy, 10 hard, 5 absent\n- [ ] Review answers and record human correctness\n- [ ] Add expected page labels for retrieval precision/recall\n- [ ] Run and save baseline/changed-configuration experiments\n- [ ] Research 25 private universities with source URLs\n- [ ] Record the 3-minute pitch video")
