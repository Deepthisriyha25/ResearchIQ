
from utils.rag_chain import get_rag_chain


def get_all_paper_context(vector_store):

    result = vector_store.get(
        include=["documents", "metadatas"]
    )

    documents = result.get("documents", [])
    metadatas = result.get("metadatas", [])

    if not documents:
        raise ValueError("No processed research papers found.")

    context_parts = []

    for document, metadata in zip(documents, metadatas):

        source = metadata.get("source", "Unknown PDF")
        page = metadata.get("page_number", "Unknown")

        context_parts.append(
            f"""
            Source: {source}
            Page: {page}

            Content:
            {document}
            """
        )

    return "\n\n".join(context_parts)


def generate_paper_summary(vector_store):

    context = get_all_paper_context(vector_store)

    chain = get_rag_chain()

    question = """
    Generate a detailed academic research paper summary
    using ONLY the provided context.

    Organize the summary into these sections:

    1. Research Objective
    2. Problem Statement
    3. Research Methodology
    4. Key Findings
    5. Results and Discussion
    6. Conclusion
    7. Limitations

    Explain each section in clear and simple English.

    Include the source PDF filename and page number
    wherever the information is available.

    Do not invent information.
    If any information is missing, mention that clearly.
    """

    return chain.invoke({
        "context": context,
        "question": question
    })


def discover_research_gaps(vector_store):

    context = get_all_paper_context(vector_store)

    chain = get_rag_chain()

    question = """
    Analyze the provided research paper content and
    identify possible research gaps.

    Organize the analysis into these sections:

    1. Existing Research Limitations
    2. Unanswered Research Questions
    3. Possible Research Gaps
    4. Future Research Directions
    5. Suggested Research Topics

    For every suggested research gap:

    - Explain why it may be a gap.
    - Mention supporting evidence from the paper.
    - Include the source filename and page number
      wherever available.

    Important instructions:

    - Use ONLY the provided research paper context.
    - Do not invent research findings or limitations.
    - Clearly distinguish explicitly stated limitations
      from AI-inferred possible research gaps.
    - If the paper does not provide enough evidence,
      clearly mention that.
    - Treat suggestions as ideas requiring human verification.
    """

    return chain.invoke({
        "context": context,
        "question": question
    })
