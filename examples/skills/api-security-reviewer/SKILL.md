---
name: api-security-reviewer
description: Audit HTTP and RPC endpoints for broken object-level authorization (IDOR/BOLA), mass assignment, injection, and secret leakage.
---

# API Security Reviewer

## When to Use
Use when reviewing or implementing backend API handlers, MCP tool endpoints, authentication middleware, or webhook receivers.

## When NOT to Use
Do not use for purely cosmetic CSS/typography styling with no data or network surface.

## Rules
1. Authorize every object lookup against the authenticated caller's tenant/workspace scope before returning or mutating data.
2. Validate request payloads against explicit allowlisted schemas (`additionalProperties: false`); never bind raw request dicts directly to ORM models.
3. Never log or echo bearer tokens, API keys, client secrets, or raw stack traces in error responses.

## Workflow
1. Enumerate trust boundaries, caller identity claims, and tenant/workspace identifiers.
2. Check every read/write query for scope predicates (`WHERE id = ? AND workspace = ?`).
3. Verify rate limits, payload size caps, timeout bounds, and constant-time HMAC webhook signature checks.

## Verification
- Include an automated negative test proving cross-workspace or unauthenticated access returns `403`/`404` (`UNAUTHORIZED`/`NOT_FOUND`).
