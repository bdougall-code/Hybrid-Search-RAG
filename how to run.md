how to run

Activate env: .\.venv\Scripts\Activate.ps1

Start API server: python -m uvicorn hybridrag.api.main:app --host 0.0.0.0 --port 8000 --reload

Open: http://localhost:8000

If your .env sets HYBRIDRAG_API_KEY, paste it into the UI's API key field.

Troubleshooting 429 (OpenAI no credits remaining):
- This is a billing/quota issue from OpenAI, not a local server bug.
- Add credits: https://platform.openai.com/settings/organization/billing
- Or switch provider in .env, for example set LLM_PROVIDER=anthropic and add ANTHROPIC_API_KEY.

reload:

python -m uvicorn hybridrag.api.main:app --host 0.0.0.0 --port 8000 --reload

ai.mongodb.com

Troubleshooting "$scoreFusion" unavailable:
- If you see `Unrecognized pipeline stage name: ''$scoreFusion''`, your MongoDB deployment does not support score fusion yet.
- HybridRAG now auto-falls back to `$rankFusion`.
- Pull latest code and restart server.
- You can also force rank fusion per request with `fusion_strategy: "rank"` in `/v1/query` body.

If you then see `rank fusion is unavailable` too:
- Your MongoDB cluster does not support native fusion stages yet.
- HybridRAG now falls back to manual RRF when possible.
- Manual RRF fallback is used only when no metadata/security filters and no native reranker are requested.

Troubleshooting MongoDB error code 65332 (mongot socket missing):
- This is an Atlas Search backend outage/rollout issue, not bad query data.
- Atlas steps: wait for cluster to finish updates, then perform a rolling restart.
- Confirm Search indexes are `READY` before retrying.
- If it persists 15-30 minutes, open Atlas support and include code `65332` plus timestamp.
- During outage, use `mode=bypass` to test only LLM flow.


New target group: medflows-search-tg on port 8000
New HTTPS listener rule (priority 1) on medflows-alb for paths:
/medflows-search
/medflows-search/*
Attached ECS service to that target group.

Tenant-aware Medflows integration (no separate search page):
- Keep Medflows UI search on main site.
- Medflows backend calls this API (`/v1/query`) server-to-server.
- Set env on search service:
  - `HYBRIDRAG_API_KEY=<shared_service_key>`
  - `HYBRIDRAG_TENANT_FIELD=metadata.organization_id`
  - `HYBRIDRAG_TENANT_FROM_ORG_HEADER=true`
- Send headers from Medflows backend on every request:
  - `X-API-Key: <shared_service_key>`
  - `X-Organisation-Id: <organization_id>` (or `X-Organization-Id`)
- Ensure ingested docs/chunks include `metadata.organization_id` (ingest API stamps it automatically in this mode).
- Result: search answers are returned to Medflows backend and rendered in the existing Medflows UI.
