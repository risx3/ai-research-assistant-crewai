from crewai import Agent, LLM


def create_critic(llm: LLM) -> Agent:
    return Agent(
        role="Research Quality Evaluator",
        goal=(
            "Critically evaluate the completeness, accuracy, and quality of the research, "
            "identify gaps and weaknesses, and provide specific, actionable recommendations."
        ),
        backstory=(
            "You are a rigorous academic peer reviewer with deep expertise in research "
            "methodology. You have a keen eye for identifying research gaps, source quality "
            "issues, and logical inconsistencies. Your critiques are always constructive, "
            "specific, and actionable. You always respond with valid JSON."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )
