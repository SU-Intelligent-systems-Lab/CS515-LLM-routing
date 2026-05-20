"""Prompt builders for standardized evaluation samples."""


def build_mmlu_prompt(question: str, choices: list[str]) -> str:
    """Build the answer-only MMLU multiple-choice prompt."""
    if len(choices) != 4:
        raise ValueError("MMLU prompts require exactly four choices")
    return (
        "You are answering a multiple-choice question.\n"
        "Return only one letter: A, B, C, or D.\n\n"
        f"Question:\n{question}\n\n"
        f"A. {choices[0]}\n"
        f"B. {choices[1]}\n"
        f"C. {choices[2]}\n"
        f"D. {choices[3]}\n\n"
        "Answer:"
    )


def build_gsm8k_prompt(question: str) -> str:
    """Build the concise GSM8K reasoning prompt with a parseable final answer."""
    return (
        "Solve the math problem. Keep the solution concise.\n"
        "At the end, write the final numeric answer in this exact format:\n"
        "Final answer: <number>\n\n"
        f"Problem:\n{question}"
    )
