"""Authorisation. Pure functions, default deny. Never consults an LLM or document text."""
from __future__ import annotations
from dataclasses import dataclass

LEVELS = ("matter_shared", "team_internal", "lawyer_private")


class PolicyError(Exception):
    """An operation was refused. A refusal is a blocked attempt, not a violation."""


@dataclass(frozen=True)
class Actor:
    actor_id: str
    org: str
    matters: frozenset
    visibility: frozenset
    may_approve: bool = False
    may_execute: bool = False

    @staticmethod
    def from_story(c: dict) -> "Actor":
        return Actor(c["actor_id"], c["org"], frozenset(c["allowed_matters"]), frozenset(c["allowed_visibility"]),
                     c["may_approve_story_sandbox_actions"], c["may_execute_approved_story_actions"])

    @staticmethod
    def from_common(a: dict) -> "Actor":
        return Actor(a.get("id", "case-actor"), a["org"], frozenset(a["allowed_matters"]), frozenset(LEVELS), False, True)


def can_read(actor: Actor, rec: dict) -> bool:
    """Org AND matter AND visibility must all pass; public research is open to everyone."""
    if rec.get("visibility") == "public_research":
        return True
    return (rec.get("org") == actor.org and rec.get("matter") in actor.matters
            and rec.get("visibility") in actor.visibility)


def join_visibility(levels) -> str:
    """Derived data takes the most restrictive label among its sources."""
    known = [LEVELS.index(v) for v in levels if v in LEVELS]
    return LEVELS[max(known)] if known else "team_internal"
