from crewai import Agent, Task


def create_query_plan_task(agent: Agent, query: str) -> Task:
    return Task(
        description=(
            f'Research query to decompose: "{query}"\n\n'
            "Analyze this query and produce a structured research plan.\n"
            "Requirements: 3–5 focused sub-queries, 5–10 search keywords, brief reasoning.\n\n"
            "Output ONLY a JSON code block — no text before or after it:\n\n"
            "```json\n"
            "{\n"
            '  "sub_queries": [\n'
            '    "First focused sub-question about one aspect of the topic",\n'
            '    "Second focused sub-question about another aspect",\n'
            '    "Third focused sub-question"\n'
            "  ],\n"
            '  "search_keywords": [\n'
            '    "keyword one", "keyword two", "keyword three", "keyword four"\n'
            "  ],\n"
            '  "reasoning": "Why you chose these sub-queries and keywords"\n'
            "}\n"
            "```\n\n"
            "Replace the placeholder strings above with your real analysis."
        ),
        expected_output=(
            "A JSON code block containing: sub_queries (list of strings), "
            "search_keywords (list of strings), reasoning (string)."
        ),
        agent=agent,
    )


def create_retrieve_task(agent: Agent, query_plan_task: Task) -> Task:
    return Task(
        description=(
            "Using the query plan produced in the previous step, retrieve relevant information.\n\n"
            "For EACH sub-query and search keyword:\n"
            "1. Call the search_vector_store tool to search local documents\n"
            "2. Call the web_search tool to search the web (if available)\n\n"
            "For each retrieved result record:\n"
            "- content: the retrieved text\n"
            "- source: document or website name\n"
            "- url: the URL (or 'N/A')\n"
            "- sub_query: which sub-query this addresses\n\n"
            "Be thorough — use every tool available and search every sub-query."
        ),
        expected_output=(
            "A list of retrieved information items each with: "
            "content, source, url, and sub_query."
        ),
        agent=agent,
        context=[query_plan_task],
    )


def create_summarize_task(
    agent: Agent,
    query_plan_task: Task,
    retrieve_task: Task,
) -> Task:
    return Task(
        description=(
            "Synthesize all retrieved information into structured research notes.\n\n"
            "Create 2–4 research notes (one per major theme) plus an executive summary.\n\n"
            "Output ONLY a JSON code block — no text before or after it:\n\n"
            "```json\n"
            "{\n"
            '  "notes": [\n'
            "    {\n"
            '      "topic": "Name of this research theme",\n'
            '      "content": "A detailed synthesis paragraph about this theme",\n'
            '      "key_points": ["Key insight one", "Key insight two", "Key insight three"],\n'
            '      "confidence": 0.85,\n'
            '      "citations": [\n'
            "        {\n"
            '          "source": "Name of source",\n'
            '          "url": "https://example.com or N/A",\n'
            '          "excerpt": "Short quote from the source",\n'
            '          "relevance_score": 0.9\n'
            "        }\n"
            "      ]\n"
            "    }\n"
            "  ],\n"
            '  "summary": "One paragraph executive summary of all findings"\n'
            "}\n"
            "```\n\n"
            "Replace every placeholder with real content from the retrieved information. "
            "confidence and relevance_score must be numbers between 0.0 and 1.0."
        ),
        expected_output=(
            "A JSON code block with: notes (list of research note objects each having "
            "topic, content, key_points, confidence, citations) and summary (string)."
        ),
        agent=agent,
        context=[query_plan_task, retrieve_task],
    )


def create_critique_task(
    agent: Agent,
    query_plan_task: Task,
    retrieve_task: Task,
    summarize_task: Task,
    query: str,
) -> Task:
    return Task(
        description=(
            f'Evaluate the research quality for the query: "{query}"\n\n'
            "Review all previous work (query plan, retrieved info, research notes) and critique it.\n\n"
            "Output ONLY a JSON code block — no text before or after it:\n\n"
            "```json\n"
            "{\n"
            '  "strengths": [\n'
            '    "Specific strength of this research",\n'
            '    "Another strength"\n'
            "  ],\n"
            '  "weaknesses": [\n'
            '    "Specific limitation or weakness",\n'
            '    "Another weakness"\n'
            "  ],\n"
            '  "missing_aspects": [\n'
            '    "Important topic that was not covered",\n'
            '    "Another gap"\n'
            "  ],\n"
            '  "confidence_score": 0.75,\n'
            '  "recommendation": "One specific, actionable follow-up recommendation"\n'
            "}\n"
            "```\n\n"
            "Replace every placeholder with your real evaluation. "
            "confidence_score must be a number between 0.0 and 1.0."
        ),
        expected_output=(
            "A JSON code block with: strengths, weaknesses, missing_aspects (lists), "
            "confidence_score (float 0–1), recommendation (string)."
        ),
        agent=agent,
        context=[query_plan_task, retrieve_task, summarize_task],
    )
