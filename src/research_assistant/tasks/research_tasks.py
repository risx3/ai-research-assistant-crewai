from crewai import Agent, Task


def create_query_plan_task(agent: Agent, query: str) -> Task:
    return Task(
        description=(
            f'Research query to decompose: "{query}"\n\n'
            "Analyze this query carefully and produce a structured research plan.\n\n"
            "Requirements:\n"
            "- Break the query into 3–5 focused sub-queries that each explore a different angle\n"
            "- Generate 5–10 search keywords optimized for both vector search and web search\n"
            "- Briefly explain your decomposition reasoning\n\n"
            "You MUST respond with ONLY the following JSON object and nothing else:\n"
            "{\n"
            '  "sub_queries": ["sub-query 1", "sub-query 2", "..."],\n'
            '  "search_keywords": ["keyword 1", "keyword 2", "..."],\n'
            '  "reasoning": "Explanation of your decomposition strategy"\n'
            "}"
        ),
        expected_output=(
            'A JSON object with keys: "sub_queries" (list of strings), '
            '"search_keywords" (list of strings), "reasoning" (string).'
        ),
        agent=agent,
    )


def create_retrieve_task(agent: Agent, query_plan_task: Task) -> Task:
    return Task(
        description=(
            "Using the query plan produced in the previous step, retrieve relevant information.\n\n"
            "For EACH sub-query and search keyword in the plan:\n"
            "1. Call the search_vector_store tool to search local documents\n"
            "2. Call the web_search tool to search the web (if available)\n\n"
            "Compile every retrieved piece of information into a structured list. "
            "For each item include:\n"
            "- content: the retrieved text (verbatim or closely paraphrased)\n"
            "- source: the document or website name\n"
            "- url: the URL (use 'N/A' if unavailable)\n"
            "- sub_query: which sub-query this addresses\n\n"
            "Be thorough — search for every sub-query and every keyword. "
            "Do not skip any search tool that is available to you."
        ),
        expected_output=(
            "A comprehensive list of retrieved information items, each with: "
            "content, source, url, and sub_query fields."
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
            "Based on the query plan and retrieved content:\n"
            "- Create 2–4 research notes, one per sub-query or major theme\n"
            "- Each note must have: a topic title, a synthesis paragraph, 3–5 bullet key points, "
            "a confidence score (0.0–1.0 based on source quality), and citations\n"
            "- Each citation must have: source name, url, a short excerpt, and a relevance_score (0.0–1.0)\n"
            "- Write a one-paragraph executive summary covering the main findings\n\n"
            "You MUST respond with ONLY the following JSON object and nothing else:\n"
            "{\n"
            '  "notes": [\n'
            "    {\n"
            '      "topic": "Topic title",\n'
            '      "content": "Synthesis paragraph...",\n'
            '      "key_points": ["point 1", "point 2", "point 3"],\n'
            '      "confidence": 0.85,\n'
            '      "citations": [\n'
            "        {\n"
            '          "source": "Source name",\n'
            '          "url": "https://example.com or N/A",\n'
            '          "excerpt": "Brief relevant quote",\n'
            '          "relevance_score": 0.9\n'
            "        }\n"
            "      ]\n"
            "    }\n"
            "  ],\n"
            '  "summary": "Executive summary paragraph..."\n'
            "}"
        ),
        expected_output=(
            'A JSON object with "notes" (list of research note objects) '
            'and "summary" (string executive summary).'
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
            f'Evaluate the research quality for the original query: "{query}"\n\n'
            "Review the query plan, retrieved information, and research notes, then:\n"
            "- Identify 2–4 specific strengths of this research\n"
            "- Identify 2–3 concrete weaknesses or limitations\n"
            "- Note 2–3 missing aspects or unexplored angles\n"
            "- Assign an overall confidence_score (0.0–1.0) reflecting research completeness\n"
            "- Write one specific, actionable recommendation for follow-up research\n\n"
            "You MUST respond with ONLY the following JSON object and nothing else:\n"
            "{\n"
            '  "strengths": ["strength 1", "strength 2"],\n'
            '  "weaknesses": ["weakness 1", "weakness 2"],\n'
            '  "missing_aspects": ["missing 1", "missing 2"],\n'
            '  "confidence_score": 0.75,\n'
            '  "recommendation": "Specific follow-up recommendation"\n'
            "}"
        ),
        expected_output=(
            'A JSON object with "strengths", "weaknesses", "missing_aspects" (lists), '
            '"confidence_score" (float 0–1), and "recommendation" (string).'
        ),
        agent=agent,
        context=[query_plan_task, retrieve_task, summarize_task],
    )
