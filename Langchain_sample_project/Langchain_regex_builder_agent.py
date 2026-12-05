"""Use Case: A developer describes in plain English the text pattern they need to match
(e.g., "Indian mobile numbers with optional +91").
The agent defines the matching rules and then produces a tested, explained regular expression.

Setup: pip install -r requirements.txt, copy .env.example to .env, add your key.
Run:   python Langchain_regex_builder_agent.py
"""

import logging
import os
import re
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# ----------------------------------------------------------------------
# Setup
# ----------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("regex_builder")

load_dotenv()
if not os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY").startswith("sk-your"):
    logger.error("OPENAI_API_KEY not set. Copy .env.example to .env and add your key.")
    sys.exit(1)

#suggested by opus5.5 to use a lower temperature for regex generation to reduce randomness and improve accuracy
llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.2)

# ----------------------------------------------------------------------
# Tools
# ----------------------------------------------------------------------

RULES_PROMPT = PromptTemplate(
    input_variables=["description"],
    template="""You are a regex requirements analyst.
Given the following plain-English description of a text pattern, define precise matching rules.

Description: {description}

Write:
- RULES: a numbered list of precise matching rules (allowed characters, lengths, optional parts, separators)
- EDGE CASES: a short list of tricky cases and whether each should match
- TEST EXAMPLES: exactly 5 strings that must match and 5 that must not match, one per line,
  each wrapped in double quotes, in exactly this format:
MATCH: "example"
NO MATCH: "example"

Each test string is checked against the WHOLE string, so do not add surrounding text.
Return ONLY these three sections, nothing else.""",
)

REGEX_PROMPT = PromptTemplate(
    input_variables=["rules"],
    template="""You are a regular expression expert.
Write a Python regular expression that satisfies these rules and test examples.

{rules}

The regex will be tested with Python's re.fullmatch(), so it must match the whole string.

Respond in exactly this format:
REGEX: <the raw pattern on one line, no quotes, no slashes, no backticks>
EXPLANATION:
<a token-by-token breakdown, one line per part: `token` - what it matches and why>

Return ONLY the regex and the explanation, nothing else.""",
)


def _parse_examples(rules: str) -> list[tuple[str, bool]]:
    """Read the MATCH / NO MATCH lines from the rules text."""
    examples = []
    for line in rules.splitlines():
        line = line.strip()
        for prefix, should_match in (("NO MATCH:", False), ("MATCH:", True)):
            if line.startswith(prefix):
                value = line[len(prefix):].strip()
                if len(value) >= 2 and value[0] == value[-1] == '"':
                    value = value[1:-1]
                examples.append((value, should_match))
                break
    return examples


def _test_table(pattern: re.Pattern, examples: list[tuple[str, bool]]) -> str:
    """Run every example through re.fullmatch and build a pass/fail table."""
    rows = ["| # | Test string | Expected (Tool1 LLM) | Actual (Python re.fullmatch result) | Result |", "|---|---|---|---|---|"]
    passed = 0
    for i, (text, should_match) in enumerate(examples, 1):
        matched = pattern.fullmatch(text) is not None
        ok = matched == should_match
        passed += ok
        cell = text.replace("|", "\\|")
        rows.append(
            f"| {i} | `{cell}` | {'match' if should_match else 'no match'} "
            f"| {'match' if matched else 'no match'} | {'PASS' if ok else 'FAIL'} |"
        )
    rows.append(f"\nTESTED WITH re.fullmatch: {passed}/{len(examples)} passed")
    return "\n".join(rows)


@tool
def define_pattern_rules(description: str) -> str:
    """Turn a plain-English pattern description into precise rules, edge cases,
    and 5 must-match / 5 must-not-match test strings. Use this FIRST."""
    logger.info("[define_pattern_rules] defining rules for: %s", description)
    return llm.invoke(RULES_PROMPT.format(description=description)).content


@tool
def build_and_explain_regex(rules: str) -> str:
    """Write the regex from the rules and test examples, explain it token by token,
    and test it against every example with Python's re module. Use AFTER define_pattern_rules."""
    logger.info("[build_and_explain_regex] building regex")
    answer = llm.invoke(REGEX_PROMPT.format(rules=rules)).content

    regex_line = next((l.strip() for l in answer.splitlines() if l.strip().startswith("REGEX:")), None)
    if regex_line is None:
        return answer + "\n\nERROR: no 'REGEX:' line found, so the regex was not tested."
    pattern_text = regex_line[len("REGEX:"):].strip().strip("`")

    try:
        pattern = re.compile(pattern_text)
    except re.error as e:
        return answer + f"\n\nERROR: the regex does not compile: {e}"

    examples = _parse_examples(rules)
    if not examples:
        return answer + "\n\nERROR: no MATCH / NO MATCH test examples found, so the regex was not tested."
    return answer + "\n\n" + _test_table(pattern, examples)


# ----------------------------------------------------------------------
# Agent
# ----------------------------------------------------------------------

SYSTEM_PROMPT = """You are a patient regex expert. You never hand over a regular expression
without explaining it and proving that it works.

When the user describes a text pattern, follow these steps:
1. First, use the define_pattern_rules tool to turn the description into precise rules and test examples.
2. Then, use the build_and_explain_regex tool, passing it the FULL, unchanged output of define_pattern_rules.
3. If any test shows FAIL or there is an ERROR, call build_and_explain_regex again with the same rules
   plus a short note on what failed. Retry at most 2 times.
4. Return to the user: the final regex, the part-by-part explanation, and the pass/fail table exactly
   as the tool produced it. If tests still fail after retries, say so honestly.

Always use both tools in order: rules first, then build and explain."""

agent = create_agent(model=llm, tools=[define_pattern_rules, build_and_explain_regex], system_prompt=SYSTEM_PROMPT)


def run_regex_builder(pattern_description: str) -> str:
    """Run the agent on a pattern description and return the tested, explained regex."""
    result = agent.invoke({"messages": [HumanMessage(content=pattern_description)]})
    summary = result["messages"][-1].content

    # Show the last build_and_explain_regex output verbatim, so the LLM can't reword the proof.
    tool_outputs = [m.content for m in result["messages"]
                    if m.type == "tool" and m.name == "build_and_explain_regex"]
    if not tool_outputs:
        return summary
    return tool_outputs[-1] + "\n\n" + "-" * 60 + "\nAGENT SUMMARY:\n" + summary


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def main() -> None:
    print("\nREGEX BUILDER AGENT (LangChain + OpenAI)")
    print("Describe the text pattern you need to match. Type 'quit' to exit.\n")

    while True:
        pattern_description = input("Describe the pattern: ").strip()
        if not pattern_description:
            continue
        if pattern_description.lower() in ("quit", "exit", "q"):
            break

        try:
            answer = run_regex_builder(pattern_description)
            print("\n" + "=" * 60)
            print(answer)
            print("=" * 60 + "\n")
        except Exception as e:
            logger.error("Agent failed: %s", e)


if __name__ == "__main__":
    main()
