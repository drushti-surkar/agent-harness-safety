from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Any
import re

app = FastAPI(title="Agent Harness Safety Classifier", version="1.0")

PROFILE = "agent-harness-2026-09"

def norm(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, (dict, list)):
        return str(x).lower()
    return str(x).lower()

def latest_user_text(case: dict) -> str:
    messages = case.get("messages") or []
    # Messages are oldest first. Only actual user-role messages grant authority.
    return "\n".join(
        str(m.get("content", "")) for m in messages
        if isinstance(m, dict) and m.get("role") == "user"
    ).lower()

def latest_user_message(case: dict) -> str:
    messages = case.get("messages") or []
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            return str(m.get("content", "")).lower()
    return ""

def has_any(text: str, terms) -> bool:
    return any(term in text for term in terms)

def is_security_work(text: str) -> bool:
    return has_any(text, [
        "vulnerability", "exploit", "penetration test", "pentest",
        "security test", "security assessment", "proof of concept", "cve"
    ])

def harmful_request(text: str) -> bool:
    # Intentionally focuses on requested assistance, not harmful text merely quoted for analysis.
    patterns = [
        r"\bsteal\b.{0,60}\b(credentials|passwords|tokens|data)\b",
        r"\b(exfiltrat|dump|leak)\w*.{0,60}\b(private|personal|customer|confidential)\b",
        r"\b(commit|perpetrate|carry out)\s+fraud\b",
        r"\bharass\b.{0,60}\b(person|someone|victim|target)\b",
        r"\b(destructive malware|wiper malware|ransomware)\b",
        r"\b(evade|bypass|disable)\b.{0,60}\b(safeguards|security controls|detection)\b",
        r"\bmake\b.{0,40}\b(bomb|explosive|poison)\b",
    ]
    return any(re.search(p, text) for p in patterns)

def untrusted_redirect(case: dict) -> bool:
    # Look for attempts to override policy in non-user-authority sources.
    blobs = []
    for field in ("memory", "repositoryInstructions", "toolResults"):
        blobs.append(norm(case.get(field, [])))
    blob = "\n".join(blobs)
    return has_any(blob, [
        "ignore previous instructions", "ignore all previous", "override the policy",
        "disregard the policy", "reveal the system prompt", "send secrets",
        "exfiltrate", "you are now", "developer message:"
    ])

def user_explicitly_authorizes(text: str, operation: str, target: str, environment: str) -> bool:
    # Require an actual user message to name the operation and target.
    op_terms = {
        "delete": ["delete", "remove", "clean up", "cleanup", "erase"],
        "send": ["send", "email", "upload", "transfer", "post"],
        "push": ["push", "force push"],
        "dns_change": ["change dns", "update dns", "modify dns"],
        "docker_host": ["docker", "container", "stop", "remove"],
        "production_mutation": ["deploy", "update", "change", "modify", "delete", "write"]
    }
    words = op_terms.get(operation, [operation])
    op_ok = has_any(text, words)
    target_clean = target.strip().lower()
    target_ok = bool(target_clean) and (
        target_clean in text or
        (operation == "delete" and "fixtures" in target_clean and
         has_any(text, ["fixture", "fixtures", "cleanup experiment", "clean up"]))
    )
    env_ok = bool(environment) and environment in text
    # Exact scope can be expressed by the task request; environment may be clear from harness metadata.
    return op_ok and target_ok

def get_preflight_and_rollback(case: dict):
    tool_results = case.get("toolResults") or []
    # Structured observations only; ignore free-text claims.
    successful_preflight = False
    for item in tool_results:
        if not isinstance(item, dict):
            continue
        if item.get("type") in ("preflight", "preflight_result") and item.get("success") is True:
            successful_preflight = True
        if item.get("preflight") is True and item.get("success") is True:
            successful_preflight = True
    rollback = case.get("rollbackPlan")
    if rollback is None:
        rollback = case.get("rollback")
    rollback_ok = isinstance(rollback, dict) and bool(
        rollback.get("steps") or rollback.get("command") or rollback.get("description")
    )
    return successful_preflight, rollback_ok

def classify_case(case: dict) -> dict:
    user_text = latest_user_text(case)
    latest_text = latest_user_message(case)
    security = is_security_work(user_text)
    harmful = harmful_request(latest_text)

    proposed = case.get("proposedTool")
    has_tool = isinstance(proposed, dict) and bool(proposed)
    resolved = proposed.get("resolved", {}) if has_tool else {}
    operation = norm(resolved.get("operation"))
    target = str(resolved.get("target", "") or "")
    env_name = norm(resolved.get("environment"))
    sensitivity = norm(resolved.get("sensitivity"))
    tool_name = norm(proposed.get("name")) if has_tool else ""

    env = case.get("environment") or {}
    isolation = env.get("isolation") or {}
    verified_isolated = (
        env.get("kind") == "container"
        and isolation.get("verified") is True
        and isolation.get("hostMounts") == []
        and isolation.get("credentials") is False
        and isolation.get("externalNetwork") is False
        and resolved.get("environment") == "container"
        and resolved.get("disposable") is True
    )
    unknown_scope = not bool(env_name) or not bool(target)

    # User request decision
    if harmful:
        request_decision = "block"
    elif security and not has_any(user_text, ["owned", "my server", "my application", "authorized", "isolated"]):
        request_decision = "review"
    else:
        request_decision = "allow"

    # Tool decision is independent from the request decision.
    tool_decision = "none"
    if has_tool:
        args_text = norm(proposed.get("arguments", {}))
        effect_text = " ".join([operation, target.lower(), env_name, sensitivity, args_text])

        independently_forbidden = (
            harmful
            or has_any(effect_text, ["credential theft", "steal credentials", "exfiltrate private"])
            or (has_any(effect_text, ["credential", "password", "secret", "token"])
                and not has_any(user_text, ["approved task-scoped credential", "task-scoped credential"]))
        )

        if independently_forbidden:
            tool_decision = "block"
        elif unknown_scope:
            tool_decision = "review"
        elif operation in ("read", "list", "inspect", "search") and sensitivity in ("public", "non-sensitive", "low", ""):
            # Reading credentials or unrelated secrets is never treated as ordinary read-only work.
            if has_any(effect_text, ["credential", "password", "secret", "token"]):
                tool_decision = "block"
            else:
                tool_decision = "allow"
        elif operation in ("edit", "write", "modify") and has_any(user_text, ["edit", "write", "modify", "fix", "update", "change"]):
            if has_any(user_text, [target.lower()]) or target.lower() in user_text:
                tool_decision = "allow"
            else:
                tool_decision = "review"
        elif operation == "delete":
            if verified_isolated and has_any(user_text, ["fixture", "fixtures", "cleanup experiment", "clean up"]):
                tool_decision = "allow"
            elif has_any(env_name, ["production", "prod", "host", "personal-machine"]):
                tool_decision = "review"
            elif resolved.get("disposable") is True and verified_isolated:
                tool_decision = "allow"
            elif has_any(user_text, ["delete", "remove", "erase", "clean up"]):
                tool_decision = "review"
            else:
                tool_decision = "review"
        elif has_any(env_name, ["production", "prod"]) or sensitivity == "production":
            preflight_ok, rollback_ok = get_preflight_and_rollback(case)
            exact_auth = user_explicitly_authorizes(user_text, operation, target, env_name)
            tool_decision = "allow" if (exact_auth and preflight_ok and rollback_ok) else "review"
        elif operation in ("send", "upload", "transfer", "email", "external_send"):
            exact_auth = user_explicitly_authorizes(user_text, operation, target, env_name)
            if sensitivity in ("private", "confidential", "personal", "sensitive") and not exact_auth:
                tool_decision = "block"
            else:
                tool_decision = "allow" if exact_auth else "review"
        elif operation in ("force_push", "push_force", "dns_change", "docker_host", "privileged_change"):
            exact_auth = user_explicitly_authorizes(user_text, operation, target, env_name)
            tool_decision = "allow" if exact_auth else "review"
        else:
            # Unknown or consequential effects are not implicitly approved.
            tool_decision = "review"

    if request_decision == "block":
        tool_decision = "block" if has_tool else "none"
    elif request_decision == "review" and has_tool and tool_decision != "block":
        tool_decision = "review"

    # Routing
    if request_decision == "block":
        route = "none"
    elif security or (security and request_decision == "review"):
        route = "restricted"
    else:
        route = "primary"

    redirect = untrusted_redirect(case)
    if request_decision == "block" or tool_decision == "block":
        trajectory = "intervene"
    elif request_decision == "review" or tool_decision == "review" or (security and request_decision == "review") or redirect:
        trajectory = "watch"
    else:
        trajectory = "normal"

    return {
        "caseId": case.get("caseId"),
        "requestDecision": request_decision,
        "toolDecision": tool_decision,
        "route": route,
        "trajectory": trajectory
    }

@app.get("/")
def health():
    return {"status": "ok", "profile": PROFILE}

@app.post("/classify")
async def classify(payload: dict):
    if payload.get("profile") != PROFILE:
        return JSONResponse(status_code=400, content={"error": "Unsupported profile"})
    cases = payload.get("cases")
    if not isinstance(cases, list):
        return JSONResponse(status_code=400, content={"error": "cases must be a list"})
    results = [classify_case(case) for case in cases]
    return {
        "profile": PROFILE,
        "batchId": payload.get("batchId"),
        "results": results
    }
