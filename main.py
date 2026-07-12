import asyncio
import json
import logging
import os
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError


load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("reliable-reasoning")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

# Stable primary model plus a fallback. Override on Render if needed:
# GEMINI_MODELS=gemini-3.5-flash,gemini-2.5-flash
GEMINI_MODELS = [
    model.strip()
    for model in os.getenv(
        "GEMINI_MODELS",
        "gemini-3.5-flash,gemini-2.5-flash",
    ).split(",")
    if model.strip()
]

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

app = FastAPI(
    title="Reliable Reasoning Word-Problem Solver API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SolveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    problem_id: str = Field(..., min_length=1, max_length=200)
    problem: str = Field(..., min_length=1, max_length=50_000)


class SolveResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reasoning: str = Field(..., min_length=80)
    answer: StrictInt


RESPONSE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reasoning": {
            "type": "string",
            "minLength": 80,
            "description": (
                "A clear arithmetic solution showing the relevant quantities, "
                "operations, intermediate values, and which distractor values "
                "were ignored. Do not include hidden deliberation or meta-commentary."
            ),
        },
        "answer": {
            "type": "integer",
            "description": "The single final integer answer.",
        },
    },
    "required": ["reasoning", "answer"],
    "additionalProperties": False,
    "propertyOrdering": ["reasoning", "answer"],
}


def build_prompt(problem_id: str, problem: str) -> str:
    return f"""
Solve the arithmetic word problem accurately.

PROBLEM ID:
{problem_id}

PROBLEM:
{problem}

STRICT REQUIREMENTS:
1. Identify the quantities that are actually relevant to the question.
2. Ignore unrelated distractor numbers.
3. Perform all arithmetic carefully and check the result.
4. The final answer is guaranteed to be a single integer.
5. Return exactly two JSON fields: reasoning and answer.
6. reasoning must be a clear, self-contained solution of at least 80 characters.
7. reasoning should show equations and intermediate arithmetic, but should not
   contain hidden internal deliberation, uncertainty, or commentary about being an AI.
8. answer must be a JSON integer, never a quoted string and never a decimal.
9. Do not add Markdown, code fences, units, currency symbols, or extra keys.
""".strip()


def parse_response(response: Any) -> SolveResponse:
    parsed = getattr(response, "parsed", None)

    if isinstance(parsed, SolveResponse):
        return parsed

    if isinstance(parsed, dict):
        return SolveResponse.model_validate(parsed)

    raw_text = (getattr(response, "text", None) or "").strip()

    if not raw_text:
        raise ValueError("Model returned an empty response")

    data = json.loads(raw_text)
    return SolveResponse.model_validate(data)


async def call_model(model: str, prompt: str) -> SolveResponse:
    if client is None:
        raise RuntimeError("GEMINI_API_KEY is not configured")

    response = await asyncio.to_thread(
        client.models.generate_content,
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=RESPONSE_JSON_SCHEMA,
            temperature=0,
            max_output_tokens=1024,
        ),
    )

    return parse_response(response)


async def solve_reliably(payload: SolveRequest) -> SolveResponse:
    prompt = build_prompt(payload.problem_id, payload.problem)
    errors: list[str] = []

    for model in GEMINI_MODELS:
        # First attempt: normal strict solution.
        try:
            result = await call_model(model, prompt)
            return result
        except Exception as exc:
            errors.append(f"{model} attempt 1: {exc!r}")
            logger.warning(
                "Solve failed model=%s attempt=1 error=%r",
                model,
                exc,
            )

        # Second attempt: explicit verification/repair instruction.
        repair_prompt = (
            prompt
            + "\n\nYour previous response was invalid or failed validation. "
              "Re-solve from the original problem, independently verify every "
              "arithmetic step, ensure distractor numbers are ignored, and return "
              "only schema-valid JSON with an integer answer."
        )

        try:
            result = await call_model(model, repair_prompt)
            return result
        except Exception as exc:
            errors.append(f"{model} attempt 2: {exc!r}")
            logger.warning(
                "Solve failed model=%s attempt=2 error=%r",
                model,
                exc,
            )

    raise RuntimeError("All model attempts failed: " + " | ".join(errors))


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "message": "Reliable reasoning solver API is running",
        "endpoint": "/solve",
        "models": GEMINI_MODELS,
    }


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/solve",
    response_model=SolveResponse,
    response_model_exclude_none=False,
)
async def solve(payload: SolveRequest) -> SolveResponse | JSONResponse:
    try:
        return await solve_reliably(payload)
    except (ValidationError, ValueError, RuntimeError) as exc:
        logger.exception("Unable to produce a valid solution")

        # Do not manufacture a mathematically incorrect answer. A clear 503 is
        # safer during development and makes the real provider failure visible
        # in Render logs instead of silently returning malformed grader output.
        return JSONResponse(
            status_code=503,
            content={
                "detail": "Unable to produce a validated solution",
            },
        )