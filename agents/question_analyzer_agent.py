"""
Question Analyzer Agent (Agent 4)
==================================
Analyzes each reference question to determine:
  - Question type (MCQ, short answer, definition, calculation, essay, diagram, etc.)
  - Expected answer format (single letter/word, paragraph, equation, table, drawing)
  - Search hints for the QA Mapping Agent

This context helps the QA Mapper know WHAT to look for in the student's text,
e.g. if the question has options, look for just an option letter like "a)" or "(B)".

Uses Strands Agent for LLM classification fallback.
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional

from strands import Agent

from config import Config
from models import get_normalizer_model

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Question type definitions
# ---------------------------------------------------------------------------

QUESTION_TYPES = {
    "mcq": {
        "label": "Multiple Choice",
        "search_hints": (
            "Look for a single letter (a, b, c, d), option number, or the option text. "
            "The student may write just 'A' or '(b)' or 'Option C' or copy the option text. "
            "Do NOT expect a full paragraph — a single character or short phrase is valid."
        ),
        "expected_length": "very_short",  # 1-10 words
    },
    "true_false": {
        "label": "True/False",
        "search_hints": (
            "Look for 'True', 'False', 'T', 'F', or a checkmark/cross. "
            "The answer is typically a single word."
        ),
        "expected_length": "very_short",
    },
    "fill_blank": {
        "label": "Fill in the Blank",
        "search_hints": (
            "Look for a single word or short phrase that fills the blank. "
            "The student may write just the missing word(s) without the full sentence."
        ),
        "expected_length": "very_short",
    },
    "one_word": {
        "label": "One-Word Answer",
        "search_hints": (
            "Look for a single word, name, term, date, or number. "
            "A one-word or one-phrase answer is completely valid."
        ),
        "expected_length": "very_short",
    },
    "short_answer": {
        "label": "Short Answer",
        "search_hints": (
            "Look for 1-3 sentences. The student may answer briefly. "
            "A short factual statement is expected."
        ),
        "expected_length": "short",  # 1-50 words
    },
    "definition": {
        "label": "Definition",
        "search_hints": (
            "Look for a definition starting with the term name or 'It is...' / 'A ... is...'. "
            "Usually 1-3 sentences."
        ),
        "expected_length": "short",
    },
    "list": {
        "label": "List / Enumerate",
        "search_hints": (
            "Look for numbered items, bullet points, or items separated by commas. "
            "The student may use '1. 2. 3.' or 'a) b) c)' or just list items on separate lines."
        ),
        "expected_length": "medium",  # 20-150 words
    },
    "calculation": {
        "label": "Calculation / Numerical",
        "search_hints": (
            "Look for mathematical expressions, equations, step-by-step working, "
            "and a final numerical answer. Check VLM data for handwritten equations. "
            "The answer likely contains numbers, operators, and units."
        ),
        "expected_length": "medium",
    },
    "derivation": {
        "label": "Derivation / Proof",
        "search_hints": (
            "Look for step-by-step mathematical derivation with equations on separate lines. "
            "Check VLM data heavily — derivations are often handwritten. "
            "May use 'therefore', 'hence', 'we get', 'LHS = RHS'."
        ),
        "expected_length": "long",  # 50-300 words
    },
    "diagram": {
        "label": "Diagram / Drawing",
        "search_hints": (
            "The student's answer is primarily a DRAWING or DIAGRAM. "
            "The OCR text may be minimal. Rely heavily on VLM data for diagram descriptions. "
            "Check matched_diagrams and visual_content_summary fields."
        ),
        "expected_length": "visual",
    },
    "essay": {
        "label": "Long Answer / Essay",
        "search_hints": (
            "Look for multiple paragraphs or a detailed explanation. "
            "The student's answer will span significant text."
        ),
        "expected_length": "long",
    },
    "comparison": {
        "label": "Compare / Contrast / Differentiate",
        "search_hints": (
            "Look for a table, side-by-side comparison, or structured points. "
            "The student may use a table format or list differences/similarities."
        ),
        "expected_length": "medium",
    },
}


CLASSIFICATION_SYSTEM_PROMPT = """You classify exam questions. Return only valid JSON. \
Valid types: mcq, true_false, fill_blank, one_word, short_answer, definition, \
list, calculation, derivation, diagram, essay, comparison."""


class QuestionAnalyzerAgent:
    """
    Agent 4 — Question Analyzer.

    Analyzes each reference question to determine:
      - question_type: e.g. 'mcq', 'calculation', 'definition', 'diagram'
      - expected_answer_format: what kind of text/content to expect
      - search_hints: guidance for the QA Mapping Agent
      - has_options: whether the question has MCQ options

    Uses a combination of rule-based detection (fast, no API calls)
    and Strands Agent LLM classification for ambiguous cases.
    """

    def __init__(self):
        self.agent = Agent(
            model=get_normalizer_model(),
            system_prompt=CLASSIFICATION_SYSTEM_PROMPT,
            tools=[],
        )
        logger.info("QuestionAnalyzerAgent initialized (Strands)")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze_questions(
        self,
        reference_questions: List[Dict],
        use_llm_fallback: bool = True,
    ) -> List[Dict]:
        """
        Analyze a list of reference questions and add type/format metadata.

        Args:
            reference_questions: List of dicts with 'question' and 'reference_answer'.
            use_llm_fallback: If True, use LLM for ambiguous question classification.

        Returns:
            The same list, with added fields:
              - question_type: str
              - question_type_label: str
              - expected_length: str
              - search_hints: str
              - has_options: bool
              - option_labels: list (if MCQ)
        """
        analyzed = []
        for idx, ref in enumerate(reference_questions):
            question = ref.get("question", "")
            reference_answer = ref.get("reference_answer", "")

            analysis = self._analyze_single(question, reference_answer, use_llm_fallback)
            enriched = {**ref, **analysis}
            analyzed.append(enriched)

            logger.info(
                f"Q{idx + 1}: type={analysis['question_type']} "
                f"({analysis['question_type_label']}) "
                f"options={analysis['has_options']}"
            )

        # Summary log
        type_counts = {}
        for a in analyzed:
            t = a["question_type"]
            type_counts[t] = type_counts.get(t, 0) + 1
        logger.info(f"Question analysis summary: {type_counts}")

        return analyzed

    # ------------------------------------------------------------------
    # Single question analysis
    # ------------------------------------------------------------------

    def _analyze_single(
        self,
        question: str,
        reference_answer: str,
        use_llm_fallback: bool = True,
    ) -> Dict[str, Any]:
        """Analyze a single question - rules first, LLM fallback if needed."""

        # Step 1: Rule-based detection (fast, no API cost)
        result = self._rule_based_classify(question, reference_answer)

        # Step 2: If rules couldn't determine, use LLM
        if result["question_type"] == "unknown" and use_llm_fallback:
            result = self._llm_classify(question, reference_answer)

        # Step 3: Attach type metadata
        type_info = QUESTION_TYPES.get(result["question_type"], QUESTION_TYPES["short_answer"])
        result["question_type_label"] = type_info["label"]
        result["search_hints"] = type_info["search_hints"]
        result["expected_length"] = type_info["expected_length"]

        return result

    # ------------------------------------------------------------------
    # Rule-based classification (fast, no API calls)
    # ------------------------------------------------------------------

    def _rule_based_classify(self, question: str, reference_answer: str) -> Dict[str, Any]:
        """Classify question type using regex patterns and heuristics."""
        q = question.lower().strip()
        ref = reference_answer.lower().strip() if reference_answer else ""

        result = {
            "question_type": "unknown",
            "has_options": False,
            "option_labels": [],
        }

        # ── MCQ detection ──
        options = self._extract_options(question)
        if options:
            result["question_type"] = "mcq"
            result["has_options"] = True
            result["option_labels"] = options
            return result

        # ── True/False ──
        if re.search(r'\b(true\s+or\s+false|true/false|state\s+(?:whether|if)\s+true|t\s*/\s*f)\b', q):
            result["question_type"] = "true_false"
            return result

        # Also check if reference answer is just True/False
        if ref in ("true", "false", "t", "f"):
            result["question_type"] = "true_false"
            return result

        # ── Fill in the blank ──
        if re.search(r'(fill\s+in\s+the\s+blank|fill\s+up|complete\s+the\s+(?:sentence|following)|_{2,})', q):
            result["question_type"] = "fill_blank"
            return result

        # ── One-word answer ──
        if re.search(r'(in\s+one\s+word|one[\s-]word\s+answer|name\s+the|who\s+(?:is|was|invented|discovered)|what\s+is\s+the\s+(?:name|capital|symbol|formula)\b)', q):
            result["question_type"] = "one_word"
            return result

        # Short reference answer = likely one-word/short
        if ref and len(ref.split()) <= 3:
            result["question_type"] = "one_word"
            return result

        # ── Diagram / Draw ──
        if re.search(r'\b(draw|sketch|diagram|figure|label\s+the\s+(?:diagram|figure)|illustrate)\b', q):
            result["question_type"] = "diagram"
            return result

        # ── Calculation / Numerical ──
        if re.search(r'\b(calculate|find\s+the\s+value|solve|compute|evaluate|determine\s+the\s+(?:value|amount|number)|how\s+(?:much|many)\b.*(?:if|when|given))', q):
            result["question_type"] = "calculation"
            return result

        # ── Derivation / Proof ──
        if re.search(r'\b(derive|prove|show\s+that|establish\s+that|verify\s+that|deduce)\b', q):
            result["question_type"] = "derivation"
            return result

        # ── Definition ──
        if re.search(r'\b(define|what\s+is\s+(?:meant\s+by|the\s+definition\s+of)|meaning\s+of)\b', q):
            result["question_type"] = "definition"
            return result

        # ── List / Enumerate ──
        if re.search(r'\b(list|enumerate|mention|name\s+(?:any\s+)?\d|write\s+(?:any\s+)?\d|give\s+(?:any\s+)?\d|state\s+(?:any\s+)?\d)', q):
            result["question_type"] = "list"
            return result

        # ── Comparison ──
        if re.search(r'\b(compare|contrast|differentiate|distinguish|difference\s+between|similarities?\s+(?:between|and))', q):
            result["question_type"] = "comparison"
            return result

        # ── Essay / Long answer markers ──
        if re.search(r'\b(explain\s+in\s+detail|describe\s+in\s+detail|discuss|elaborate|write\s+(?:a\s+)?(?:short\s+)?(?:note|essay|paragraph)\s+on|write\s+about|critically\s+(?:examine|analyze|discuss))', q):
            result["question_type"] = "essay"
            return result

        # ── Short answer (generic explain/describe) ──
        if re.search(r'\b(explain|describe|state|what\s+(?:is|are|do|does|was|were)|why\s+(?:is|are|do|does)|how\s+(?:is|are|do|does))\b', q):
            result["question_type"] = "short_answer"
            return result

        # Fallback based on reference answer length
        if ref:
            word_count = len(ref.split())
            if word_count <= 5:
                result["question_type"] = "one_word"
            elif word_count <= 50:
                result["question_type"] = "short_answer"
            elif word_count <= 150:
                result["question_type"] = "essay"
            else:
                result["question_type"] = "essay"
            return result

        return result

    # ------------------------------------------------------------------
    # Option extraction for MCQs
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_options(question: str) -> List[str]:
        """
        Extract MCQ options from a question.

        Looks for patterns like:
          a) option text    A) option text
          (a) option text   (A) option text
          a. option text    A. option text
          1) option text    1. option text
        """
        lines = question.split("\n")
        full_text = question

        # Pattern 1: Options on separate lines
        option_pattern = re.compile(
            r'^\s*(?:\(?([a-dA-D1-4])\)?[.)\]]\s*(.+?))\s*$',
            re.MULTILINE,
        )
        matches = option_pattern.findall(full_text)
        if len(matches) >= 2:
            return [f"{label.upper()}) {text.strip()}" for label, text in matches]

        # Pattern 2: Options in a single line separated by spaces
        inline_pattern = re.compile(
            r'(?:\(?([a-dA-D])\)?[.)\]]\s*([^()\n]+?))\s*(?=\(?[a-dA-D]\)?[.)\]]|$)',
        )
        matches = inline_pattern.findall(full_text)
        if len(matches) >= 2:
            return [f"{label.upper()}) {text.strip()}" for label, text in matches]

        # Pattern 3: Check for "options:" or "choices:" keyword
        if re.search(r'\b(options?|choices?)\s*:', full_text, re.IGNORECASE):
            return ["(options detected)"]

        return []

    # ------------------------------------------------------------------
    # LLM classification fallback (via Strands Agent)
    # ------------------------------------------------------------------

    def _llm_classify(self, question: str, reference_answer: str) -> Dict[str, Any]:
        """Use Strands Agent to classify questions that rules couldn't handle."""
        valid_types = list(QUESTION_TYPES.keys())

        prompt = f"""Classify this exam question into exactly ONE type.

Question: "{question}"
Reference Answer (for context): "{reference_answer[:200]}"

Valid types: {', '.join(valid_types)}

Rules:
- If the question has options (a/b/c/d or 1/2/3/4), it's "mcq"
- If it asks to draw/sketch, it's "diagram"
- If it asks to calculate/solve/find value, it's "calculation"
- If it asks to define, it's "definition"
- If it asks to list/name/mention items, it's "list"
- If the reference answer is just 1-3 words, it's "one_word"

Return ONLY a JSON object:
{{"question_type": "<type>", "has_options": true/false}}"""

        try:
            result = self.agent(prompt)

            # Extract text from Strands agent response
            text = ""
            if hasattr(result, 'message') and result.message:
                content = result.message.get('content', [])
                for block in content:
                    if isinstance(block, dict) and block.get('text'):
                        text += block['text']
            if not text:
                text = str(result).strip()

            # Clean markdown fences
            if text.startswith("```"):
                text = "\n".join(text.split("\n")[1:-1])

            parsed = json.loads(text)

            q_type = parsed.get("question_type", "short_answer")
            if q_type not in valid_types:
                q_type = "short_answer"

            return {
                "question_type": q_type,
                "has_options": parsed.get("has_options", False),
                "option_labels": [],
            }

        except Exception as e:
            logger.warning(f"LLM classification failed: {e} — defaulting to short_answer")
            return {
                "question_type": "short_answer",
                "has_options": False,
                "option_labels": [],
            }
