"""HTTP API for Breaking Point (FastAPI).

Run locally with::

    uv run uvicorn api.main:app --reload

Endpoints:

* ``POST /analyze``: an argument map (``argument`` as JSON, or ``yaml`` as text) plus
  ``options``; returns one :class:`~breakingpoint.report.AnalysisResult`.
* ``POST /validate``: the same body; returns validation errors and warnings only.
* ``GET /examples`` and ``GET /examples/{name}``: the bundled fictional demo and textbook cases.
* ``GET /schema``: the JSON Schema for argument maps.
* ``GET /health``: liveness check (used by the hosting platform and the UI's cold-start notice).

Invalid input returns HTTP 422 with ``{"errors": [...], "warnings": [...]}``, where each issue
has ``level``, ``code``, ``message`` and ``path``.
"""

from __future__ import annotations

import os
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from breakingpoint import __version__
from breakingpoint.correlation import ScenarioError
from breakingpoint.examples import example_text, get_example, list_examples
from breakingpoint.model import (
    ArgumentMapError,
    Issue,
    ValidationReport,
    check,
    json_schema,
    map_from_data,
    parse_text,
)
from breakingpoint.report import AnalysisError, AnalysisOptions, AnalysisResult, analyze

app = FastAPI(
    title="Breaking Point API",
    version=__version__,
    description=(
        "Fault-tree analysis for scientific arguments: the probability a conclusion holds, its "
        "minimal cut sets (the smallest groups of studies whose failure collapses it), "
        "importance measures and correlated failures."
    ),
)

_origins = [
    o.strip() for o in os.environ.get("BREAKINGPOINT_CORS_ORIGINS", "*").split(",") if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)
app.add_middleware(GZipMiddleware, minimum_size=2_000)


class IssueOut(BaseModel):
    """One validation finding."""

    level: str
    code: str
    message: str
    path: str


class ValidationOut(BaseModel):
    """Result of ``POST /validate``."""

    ok: bool
    errors: list[IssueOut]
    warnings: list[IssueOut]


class MapBody(BaseModel):
    """An argument map as JSON (``argument``) or as YAML text (``yaml``): exactly one."""

    model_config = ConfigDict(extra="forbid")

    argument: dict[str, Any] | None = None
    yaml: str | None = Field(default=None, max_length=500_000)

    @model_validator(mode="after")
    def _exactly_one(self) -> MapBody:
        if (self.argument is None) == (self.yaml is None):
            raise ValueError("send exactly one of 'argument' (JSON) or 'yaml' (text)")
        return self

    def raw(self) -> Any:
        """The map as plain data, parsed from YAML when needed."""
        return self.argument if self.argument is not None else parse_text(self.yaml or "")


class AnalyzeBody(MapBody):
    """Body of ``POST /analyze``."""

    options: AnalysisOptions = Field(default_factory=AnalysisOptions)


def _issue(i: Issue) -> IssueOut:
    return IssueOut(level=i.level, code=i.code, message=i.message, path=i.path)


def _validation(report: ValidationReport) -> ValidationOut:
    return ValidationOut(
        ok=report.ok,
        errors=[_issue(i) for i in report.errors],
        warnings=[_issue(i) for i in report.warnings],
    )


def _unprocessable(errors: list[IssueOut], warnings: list[IssueOut] | None = None) -> HTTPException:
    return HTTPException(
        status_code=422,
        detail={
            "errors": [e.model_dump() for e in errors],
            "warnings": [w.model_dump() for w in warnings or []],
        },
    )


@app.exception_handler(HTTPException)
async def _http_error(_: Request, exc: HTTPException) -> JSONResponse:
    if isinstance(exc.detail, dict):
        return JSONResponse(status_code=exc.status_code, content=exc.detail)
    return JSONResponse(
        status_code=exc.status_code, content={"errors": [{"message": str(exc.detail)}]}
    )


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok", "version": __version__}


@app.post("/validate", response_model=ValidationOut)
def validate(body: MapBody) -> ValidationOut:
    """Validation errors and warnings for an argument map (always HTTP 200)."""
    try:
        data = body.raw()
    except ArgumentMapError as exc:
        return _validation(ValidationReport(exc.issues, ()))
    return _validation(check(data))


@app.post("/analyze", response_model=AnalysisResult)
def analyze_endpoint(body: AnalyzeBody) -> AnalysisResult:
    """Analyse an argument map. Invalid maps or settings return HTTP 422 with reasons.

    Declared with ``def`` (not ``async``) so the CPU-bound work runs in the thread pool.
    """
    try:
        data = body.raw()
        report = check(data)
        if not report.ok:
            raise _unprocessable(
                [_issue(i) for i in report.errors], [_issue(i) for i in report.warnings]
            )
        return analyze(map_from_data(data), body.options)
    except ArgumentMapError as exc:
        raise _unprocessable([_issue(i) for i in exc.issues]) from exc
    except ScenarioError as exc:
        raise _unprocessable(
            [
                IssueOut(level="error", code="settings", message=m, path="options")
                for m in exc.messages
            ]
        ) from exc
    except AnalysisError as exc:
        raise _unprocessable(
            [IssueOut(level="error", code="analysis", message=str(exc), path="options")]
        ) from exc


@app.get("/examples")
def examples() -> list[dict[str, str]]:
    """Names and titles of the bundled examples (fictional demo first)."""
    return list_examples()


@app.get("/examples/{name:path}")
def example(name: str) -> dict[str, Any]:
    """One example as JSON (``argument``) and as YAML text (``yaml``)."""
    try:
        m = get_example(name)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"no example named {name!r}") from None
    data = m.model_dump(mode="json", exclude_none=True)
    text = example_text(name) or yaml.safe_dump(
        data, sort_keys=False, allow_unicode=True, width=100
    )
    return {"name": name, "title": m.title, "argument": data, "yaml": text}


@app.get("/schema")
def schema() -> dict[str, Any]:
    """The JSON Schema for argument maps."""
    return json_schema()
