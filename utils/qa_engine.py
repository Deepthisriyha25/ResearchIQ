
from utils.rag_chain import get_rag_chain


def ask_question(vector_store, question):

    stored_data = vector_store.get(
        include=["metadatas"]
    )

    metadatas = stored_data.get("metadatas", [])

    paper_names = sorted({
        metadata.get("source")
        for metadata in metadatas
        if metadata.get("source")
    })

    search_queries = [
        question,
        "research aim objectives purpose of the study",
        "research questions investigated by the authors",
        "research methodology participants instruments data collection",
        "main findings results and discussion",
        "limitations of the study and future research",
        "conclusion and implications"
    ]

    context_parts = []
    sources = []
    seen_chunks = set()

    for paper_name in paper_names:

        for search_query in search_queries:

            results = vector_store.similarity_search(
                search_query,
                k=2,
                filter={"source": paper_name}
            )

            for result in results:

                chunk_key = (
                    paper_name,
                    result.metadata.get("page_number"),
                    result.page_content
                )

                if chunk_key in seen_chunks:
                    continue

                seen_chunks.add(chunk_key)

                page = result.metadata.get(
                    "page_number", "Unknown"
                )

                context_parts.append(
                    f"""
                    Source PDF: {paper_name}
                    Page Number: {page}

                    Research Content:
                    {result.page_content}
                    """
                )

                sources.append({
                    "source": paper_name,
                    "page_number": page
                })

    if not context_parts:
        raise ValueError("No relevant research content found.")

    context = "\n\n".join(context_parts)

    chain = get_rag_chain()

    enhanced_question = f"""
    User Question:
    {question}

    Instructions:

    1. Analyze every uploaded paper separately.
    2. Give priority to research objectives and
       official research questions stated by authors.
    3. Do not confuse interview questions or survey
       questions with official research questions.
    4. Extract methodology, findings, limitations
       and conclusions only when supported by context.
    5. Mention exact PDF filenames and page numbers.
    6. Never invent missing information.
    7. If information is not found in retrieved context,
       clearly say it was not found in the retrieved context.
    8. Use clear headings and simple English.
    """

    answer = chain.invoke({
        "context": context,
        "question": enhanced_question
    })

    unique_sources = []
    seen_sources = set()

    for source in sources:

        source_key = (
            source["source"],
            source["page_number"]
        )

        if source_key not in seen_sources:
            seen_sources.add(source_key)
            unique_sources.append(source)

    return {
        "answer": answer,
        "sources": unique_sources
    }
