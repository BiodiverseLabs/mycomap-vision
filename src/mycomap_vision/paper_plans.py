"""Which frozen analysis plan opens which sealed test.

Each sealed test release has a plan of its own in the private research repo: a freeze tag, and
the config's path at that tag. The plan is found from the test release's id, never from the
config given, so one test's tag can never open another. A test release with no plan here stays
closed. Draft test releases (`dry-...-test`) are not sealed and need none.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Plan:
    test: str           # the sealed test release's id
    tag: str            # its first freeze tag; amendments are <tag>-a1, -a2, ...
    config: str         # the config's path in the research repo, at the tag


V1 = Plan("v1-test", "paper-analysis-freeze-v1", "paper/analysis-v1.json")
V2 = Plan("v2-test", "paper-analysis-freeze-v2", "paper/analysis-v2.json")
PLANS = {p.test: p for p in (V1, V2)}


class NoPlan(RuntimeError):
    """A sealed test release that no frozen plan names."""


def plan_for(test_id: str) -> Plan:
    plan = PLANS.get(str(test_id))
    if plan is None:
        raise NoPlan(f"{test_id}: no analysis plan names this sealed test release (plans are for "
                     f"{', '.join(PLANS)}), so it stays closed")
    return plan


def plan_of(rel) -> Plan:
    """The plan of a test release: by its id, or for a draft by the test it rehearses."""
    if rel.manifest.get("draft"):
        return plan_for(f"{rel.manifest.get('test_for')}-test")
    return plan_for(rel.id)


def tagged(plan: Plan, research_dir: Path) -> bool:
    """Whether the plan's freeze tag exists in the research repo."""
    r = subprocess.run(["git", "-C", str(research_dir), "tag", "-l", plan.tag],
                       capture_output=True, text=True, check=False)
    return r.returncode == 0 and r.stdout.strip() == plan.tag
