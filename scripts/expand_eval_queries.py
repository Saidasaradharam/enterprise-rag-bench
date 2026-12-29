from __future__ import annotations

import json
from pathlib import Path

CORPUS = Path("data/raw/fastapi_repo/docs/en/docs")
BASE_QUERIES = Path("eval/golden_queries.jsonl")
OUT_50 = Path("eval/golden_queries_50.jsonl")
OUT_OOD = Path("eval/ood_queries.jsonl")

CANDIDATE_QUERIES = [
    ("tutorial", "How do I define a minimal FastAPI app and run it with a path operation?", ["tutorial/first-steps.md"]),
    ("tutorial", "How do I validate path parameters with Python type hints and enums?", ["tutorial/path-params.md"]),
    ("tutorial", "How do I declare a request body using a Pydantic BaseModel?", ["tutorial/body.md"]),
    ("tutorial", "How do I filter outgoing fields with response_model in FastAPI?", ["tutorial/response-model.md"]),
    ("tutorial", "How do I return different status codes like 201 Created from a path operation?", ["tutorial/response-status-code.md"]),
    ("tutorial", "How do I read HTTP headers using Header parameters in FastAPI?", ["tutorial/header-params.md"]),
    ("tutorial", "How do I read cookies using Cookie parameters in FastAPI?", ["tutorial/cookie-params.md"]),
    ("tutorial", "How do I enable CORS using CORSMiddleware in FastAPI?", ["tutorial/cors.md"]),
    ("tutorial", "How do I configure SQLModel or SQL databases in a FastAPI app?", ["tutorial/sql-databases.md"]),
    ("tutorial", "How do I run tasks after returning a response using BackgroundTasks?", ["tutorial/background-tasks.md"]),
    ("tutorial", "How do I add custom HTTP middleware in FastAPI?", ["tutorial/middleware.md"]),
    ("tutorial", "How do I serve static files using StaticFiles in FastAPI?", ["tutorial/static-files.md"]),
    ("tutorial", "How do I split a larger FastAPI app into routers with APIRouter?", ["tutorial/bigger-applications.md"]),
    ("exact_api", "How do I use Depends for dependency injection in FastAPI?", ["tutorial/dependencies/index.md"]),
    ("exact_api", "How do I use a Python class as a dependency in FastAPI?", ["tutorial/dependencies/classes-as-dependencies.md"]),
    ("exact_api", "How do I chain sub-dependencies with Depends in FastAPI?", ["tutorial/dependencies/sub-dependencies.md"]),
    ("exact_api", "How do I apply global dependencies to the entire FastAPI application?", ["tutorial/dependencies/global-dependencies.md"]),
    ("exact_api", "How do I use yield inside a FastAPI dependency for cleanup?", ["tutorial/dependencies/dependencies-with-yield.md"]),
    ("exact_api", "How do I implement JWT bearer token authentication with OAuth2 in FastAPI?", ["tutorial/security/oauth2-jwt.md"]),
    ("tutorial", "How do I retrieve the current authenticated user via Depends?", ["tutorial/security/get-current-user.md"]),
    ("tutorial", "How do I handle multiple response schemas like UserIn and UserOut?", ["tutorial/extra-models.md"]),
    ("advanced", "How do I build real-time WebSocket endpoints in FastAPI?", ["advanced/websockets.md"]),
    ("advanced", "How do I return HTMLResponse, StreamingResponse, or FileResponse?", ["advanced/custom-response.md"]),
    ("advanced", "How do I mount sub-applications in FastAPI?", ["advanced/sub-applications.md"]),
    ("advanced", "How do I load environment variables with pydantic-settings in FastAPI?", ["advanced/settings.md"]),
    ("advanced", "How do I run async endpoint tests using httpx AsyncClient?", ["advanced/async-tests.md"]),
    ("advanced", "How do I render Jinja2 HTML templates in FastAPI?", ["advanced/templates.md"]),
    ("advanced", "How do I return custom headers or cookies directly using Response?", ["advanced/response-headers.md", "advanced/response-cookies.md"]),
    ("deployment", "How do I deploy a FastAPI app inside a Docker container?", ["deployment/docker.md"]),
    ("deployment", "How do I run FastAPI behind HTTPS and a proxy in production?", ["deployment/https.md"]),
]

OOD_QUERIES = [
    {"id": "ood01", "query": "How do I bake a crusty sourdough loaf at home?"},
    {"id": "ood02", "query": "What is the capital city of Mars?"},
    {"id": "ood03", "query": "Explain the offside rule in professional football."},
    {"id": "ood04", "query": "How do I tune guitar strings to Drop D?"},
    {"id": "ood05", "query": "What caused the collapse of the Bronze Age?"},
    {"id": "ood06", "query": "Give me a workout split for building shoulder strength."},
    {"id": "ood07", "query": "How do I repot an indoor monstera plant?"},
    {"id": "ood08", "query": "What is the freezing point of liquid nitrogen in Kelvin?"},
]


def main() -> None:
    existing = [
        json.loads(line)
        for line in BASE_QUERIES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seen_queries = {row["query"].strip().lower() for row in existing}
    existing_ids = [row["id"] for row in existing]
    next_num = len(existing) + 1

    added = 0
    skipped_missing = []
    merged = list(existing)

    for category, q_text, sources in CANDIDATE_QUERIES:
        if q_text.strip().lower() in seen_queries:
            continue
        valid_sources = [s for s in sources if (CORPUS / s).exists()]
        if not valid_sources:
            skipped_missing.append((q_text, sources))
            continue
        qid = f"q{next_num:02d}"
        while qid in existing_ids:
            next_num += 1
            qid = f"q{next_num:02d}"
        merged.append(
            {
                "id": qid,
                "category": category,
                "query": q_text,
                "expected_sources": valid_sources,
            }
        )
        seen_queries.add(q_text.strip().lower())
        existing_ids.append(qid)
        next_num += 1
        added += 1

    OUT_50.write_text(
        "\n".join(json.dumps(r) for r in merged) + "\n", encoding="utf-8"
    )
    OUT_OOD.write_text(
        "\n".join(json.dumps(r) for r in OOD_QUERIES) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(merged)} queries ({len(existing)} existing + {added} added) to {OUT_50}")
    print(f"Wrote {len(OOD_QUERIES)} out-of-domain queries to {OUT_OOD}")
    if skipped_missing:
        print("Skipped (file not found in corpus):")
        for q_text, srcs in skipped_missing:
            print(f"  - {srcs} ({q_text})")


if __name__ == "__main__":
    main()