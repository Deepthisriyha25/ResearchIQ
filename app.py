
import streamlit as st

from utils.pdf_processor import extract_pages_from_pdf
from utils.text_splitter import split_documents
from utils.vector_store import create_vector_store
from utils.qa_engine import ask_question
from utils.research_insights import (
    generate_paper_summary,
    discover_research_gaps
)


st.set_page_config(
    page_title="ResearchIQ",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# SESSION STATE

defaults = {
    "vector_store": None,
    "uploaded_papers": [],
    "total_pages": 0,
    "questions_answered": 0,
    "insights_generated": 0,
    "summary": None,
    "gaps": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# CUSTOM CSS

st.markdown("""
<style>

.stApp {
    background: #0b1120;
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background: #111a2e;
    border-right: 1px solid #25314a;
}

h1, h2, h3 {
    color: #f8fafc !important;
}

p, label {
    color: #cbd5e1;
}

/* Dashboard metrics */

[data-testid="stMetric"] {
    background: #151f35;
    border: 1px solid #293750;
    padding: 20px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
}

/* PDF uploader */

[data-testid="stFileUploader"] {
    background: #111a2e !important;
    border: 1px dashed #8173f2 !important;
    border-radius: 16px !important;
    padding: 16px !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: #18243b !important;
    border: 1px dashed #8173f2 !important;
    border-radius: 12px !important;
}

[data-testid="stFileUploaderDropzoneInstructions"] {
    color: #ffffff !important;
}

[data-testid="stFileUploaderDropzoneInstructions"] span {
    color: #e2e8f0 !important;
}

[data-testid="stFileUploader"] button {
    background: #6756e8 !important;
    color: #ffffff !important;
    border: none !important;
}

[data-testid="stFileUploader"] button p {
    color: #ffffff !important;
}

[data-testid="stFileUploader"] small {
    color: #cbd5e1 !important;
}

[data-testid="stFileUploaderFileName"] {
    color: #ffffff !important;
}

/* Main buttons */

.stButton > button {
    background: #6756e8 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 9px !important;
    padding: 10px 20px !important;
    font-weight: 600 !important;
}

.stButton > button:hover {
    background: #5141c8 !important;
    color: #ffffff !important;
}

/* Text area */

.stTextArea textarea {
    background: #151f35 !important;
    color: #ffffff !important;
    border: 1px solid #35435e !important;
}

/* Cards */

.research-card {
    background: #151f35;
    border: 1px solid #293750;
    border-radius: 15px;
    padding: 22px;
    margin-bottom: 15px;
}

.hero {
    background: linear-gradient(120deg, #22204a, #172b49);
    border: 1px solid #39356c;
    border-radius: 18px;
    padding: 30px;
    margin-bottom: 25px;
}

.hero p {
    color: #cbd5e1;
}

</style>
""", unsafe_allow_html=True)


# SIDEBAR

with st.sidebar:

    st.markdown("# 📚 ResearchIQ")

    st.caption("AI-Powered Research Workspace")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Dashboard",
            "📄 Paper Analyzer",
            "🤖 AI Assistant",
            "🔍 Research Insights"
        ]
    )

    st.divider()

    st.caption("Your intelligent research workspace")


# DASHBOARD

if page == "🏠 Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>Research, Reimagined.</h1>
        <p>
        Your intelligent research workspace.
        Upload academic papers, explore their content,
        and discover meaningful research insights.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Your Research Workspace")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Papers Uploaded",
        len(st.session_state.uploaded_papers)
    )

    col2.metric(
        "Pages Processed",
        st.session_state.total_pages
    )

    col3.metric(
        "Questions Answered",
        st.session_state.questions_answered
    )

    col4.metric(
        "Insights Generated",
        st.session_state.insights_generated
    )

    st.markdown("""
    <div class="research-card">
        <h3>Get Started with ResearchIQ</h3>
        <p>
        Upload your research papers and explore them
        using intelligent AI-powered tools.
        </p>
        <p>📄 Upload and analyze research papers</p>
        <p>🤖 Ask questions about your papers</p>
        <p>🔍 Generate summaries and discover possible research gaps</p>
    </div>
    """, unsafe_allow_html=True)


# PAPER ANALYZER

elif page == "📄 Paper Analyzer":

    st.title("Paper Analyzer")

    st.write(
        "Upload your academic research papers in PDF format."
    )

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="research_pdf_uploader"
    )

    if uploaded_files:

        st.success(
            f"{len(uploaded_files)} PDF file(s) selected."
        )

        for file in uploaded_files:
            st.write(f"📄 {file.name}")

    st.markdown("---")

    if st.button(
        "Process Research Papers",
        use_container_width=True
    ):

        if not uploaded_files:

            st.warning(
                "Please select at least one PDF file before processing."
            )

        else:

            all_chunks = []
            uploaded_names = []
            total_pages = 0

            progress = st.progress(0)

            try:

                for index, uploaded_file in enumerate(uploaded_files):

                    pdf_bytes = uploaded_file.getvalue()

                    pages = extract_pages_from_pdf(pdf_bytes)

                    if not pages:
                        st.warning(
                            f"No readable text found in {uploaded_file.name}"
                        )
                        continue

                    chunks = split_documents(pages)

                    for chunk in chunks:
                        chunk["source"] = uploaded_file.name

                    all_chunks.extend(chunks)

                    uploaded_names.append(uploaded_file.name)

                    total_pages += len(pages)

                    progress.progress(
                        (index + 1) / len(uploaded_files)
                    )

                if not all_chunks:

                    st.error(
                        "No readable PDF content was found. "
                        "Please upload a text-based PDF."
                    )

                else:

                    vector_store = create_vector_store(all_chunks)

                    st.session_state.vector_store = vector_store

                    st.session_state.uploaded_papers = uploaded_names

                    st.session_state.total_pages = total_pages

                    st.session_state.summary = None
                    st.session_state.gaps = None

                    st.success(
                        "Research papers processed successfully!"
                    )

                    st.subheader("Processed Papers")

                    for name in uploaded_names:
                        st.write(f"📄 {name}")

                    st.info(
                        "Your papers are ready for AI-powered analysis."
                    )

            except Exception as error:

                st.error(
                    f"PDF processing failed: {error}"
                )

    if st.session_state.uploaded_papers:

        st.divider()

        st.subheader("Uploaded Research Papers")

        for name in st.session_state.uploaded_papers:
            st.write(f"📄 {name}")


# AI ASSISTANT

elif page == "🤖 AI Assistant":

    st.title("AI Research Assistant")

    st.write(
        "Ask questions and receive answers based on your uploaded research papers."
    )

    if st.session_state.vector_store is None:

        st.info(
            "Upload and process your research papers first."
        )

    else:

        question = st.text_area(
            "Enter your research question",
            placeholder="Example: What is the main objective of this research?",
            height=120
        )

        if st.button(
            "Ask AI",
            use_container_width=True
        ):

            if not question.strip():

                st.warning("Please enter a question.")

            else:

                try:

                    with st.spinner(
                        "Analyzing your research papers..."
                    ):

                        result = ask_question(
                            st.session_state.vector_store,
                            question
                        )

                    st.session_state.questions_answered += 1

                    st.subheader("AI Answer")

                    st.markdown(
                        '<div class="research-card">'
                        + result["answer"]
                        + '</div>',
                        unsafe_allow_html=True
                    )

                    st.subheader("Source References")

                    for source in result["sources"]:

                        st.write(
                            f'📄 {source["source"]} '
                            f'— Page {source["page_number"]}'
                        )

                except Exception as error:

                    st.error(
                        f"Unable to generate answer: {error}"
                    )


# RESEARCH INSIGHTS

elif page == "🔍 Research Insights":

    st.title("Research Insights")

    st.write(
        "Generate academic summaries and explore possible research gaps."
    )

    if st.session_state.vector_store is None:

        st.info(
            "Upload and process research papers first."
        )

    else:

        tab1, tab2 = st.tabs(
            [
                "📖 Paper Summary",
                "💡 Research Gap Discovery"
            ]
        )

        with tab1:

            st.subheader("AI Research Paper Summary")

            st.write(
                "Generate a structured summary of your uploaded papers."
            )

            if st.button(
                "Generate Summary",
                key="summary_button",
                use_container_width=True
            ):

                try:

                    with st.spinner(
                        "Generating research summary..."
                    ):

                        st.session_state.summary = generate_paper_summary(
                            st.session_state.vector_store
                        )

                    st.session_state.insights_generated += 1

                except Exception as error:

                    st.error(
                        f"Summary generation failed: {error}"
                    )

            if st.session_state.summary:

                st.markdown("### Research Summary")

                st.markdown(st.session_state.summary)

        with tab2:

            st.subheader("Research Gap Discovery")

            st.write(
                "Explore limitations, unanswered questions "
                "and possible future research directions."
            )

            if st.button(
                "Discover Research Gaps",
                key="gaps_button",
                use_container_width=True
            ):

                try:

                    with st.spinner(
                        "Analyzing possible research gaps..."
                    ):

                        st.session_state.gaps = discover_research_gaps(
                            st.session_state.vector_store
                        )

                    st.session_state.insights_generated += 1

                except Exception as error:

                    st.error(
                        f"Research gap analysis failed: {error}"
                    )

            if st.session_state.gaps:

                st.markdown("### Research Gap Analysis")

                st.markdown(st.session_state.gaps)

                st.caption(
                    "AI-generated research gap suggestions "
                    "require verification against the original literature."
                )
