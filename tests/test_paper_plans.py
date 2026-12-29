"""Each sealed test opens only under its own frozen plan (paper_plans.py)."""
import json
import subprocess
from types import SimpleNamespace as NS

import pytest

from mycomap_vision import expert_ids, paper_plans, paper_score

CODE = "abcdef1234567"


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def research(tmp_path):
    """A research repo holding both tests' configs; nothing tagged yet."""
    repo = tmp_path / "research"
    (repo / "paper").mkdir(parents=True)
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "t@example.org")
    git(repo, "config", "user.name", "t")
    bodies = {}
    for plan in (paper_plans.V1, paper_plans.V2):
        bodies[plan.test] = json.dumps({"format": 1, "code_commit": CODE, "is": plan.test}).encode()
        (repo / plan.config).write_bytes(bodies[plan.test])
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "plans")
    return repo, bodies


def guard(repo, body, plan):
    return paper_score.guard(True, body, json.loads(body), repo, CODE, plan=plan)


def test_v1s_tag_never_opens_v2s_test(research):
    repo, bodies = research
    git(repo, "tag", paper_plans.V1.tag)
    assert guard(repo, bodies["v1-test"], paper_plans.V1)["tag"] == paper_plans.V1.tag
    for body in bodies.values():
        with pytest.raises(paper_score.FrozenError, match="no tag paper-analysis-freeze-v2"):
            guard(repo, body, paper_plans.V2)


def test_v2s_test_opens_with_its_own_tag_and_config_only(research):
    repo, bodies = research
    git(repo, "tag", paper_plans.V2.tag)
    assert guard(repo, bodies["v2-test"], paper_plans.V2)["tag"] == paper_plans.V2.tag
    with pytest.raises(paper_score.FrozenError, match="not the one tagged"):
        guard(repo, bodies["v1-test"], paper_plans.V2)
    with pytest.raises(paper_score.FrozenError, match="no tag paper-analysis-freeze-v1"):
        guard(repo, bodies["v1-test"], paper_plans.V1)


def test_a_v2_amendment_continues_v2s_chain_not_v1s(research, monkeypatch):
    repo, bodies = research
    for plan in (paper_plans.V1, paper_plans.V2):
        git(repo, "tag", plan.tag)
    doc = {**json.loads(bodies["v2-test"]), "amends": {
        "tag": paper_plans.V2.tag, "reason": "r", "paths": [], "code_files": []}}
    body = json.dumps(doc).encode()
    (repo / paper_plans.V2.config).write_bytes(body)
    git(repo, "commit", "-q", "-am", "a1")
    git(repo, "tag", paper_plans.V2.tag + "-a1")
    monkeypatch.setattr(paper_score, "code_changes", lambda a, b: [])
    assert guard(repo, body, paper_plans.V2)["tag"] == paper_plans.V2.tag + "-a1"
    assert guard(repo, bodies["v1-test"], paper_plans.V1)["tag"] == paper_plans.V1.tag


def test_an_amendment_names_a_known_tag_exactly():
    a = {"reason": "r", "paths": [], "code_files": []}
    for ok in ("paper-analysis-freeze-v1", "paper-analysis-freeze-v2-a3"):
        paper_score.check_amends({"amends": {**a, "tag": ok}})
    for bad in ("paper-analysis-freeze-v3", "paper-analysis-freeze-v2-x", "", None):
        with pytest.raises(ValueError, match="parent tag"):
            paper_score.check_amends({"amends": {**a, "tag": bad}})


def rel(rid, base, draft=False):
    return NS(id=rid, manifest={"test_for": base, "draft": draft})


def test_the_inat_and_expert_runs_wait_for_the_tests_own_tag(research):
    repo, _ = research
    git(repo, "tag", paper_plans.V1.tag)
    assert expert_ids.freeze_tagged(rel("v1-test", "v1"), repo)
    assert not expert_ids.freeze_tagged(rel("v2-test", "v2"), repo)
    assert not expert_ids.freeze_tagged(rel("dry-20270101-000000-test", "v2", True), repo)
    git(repo, "tag", paper_plans.V2.tag)
    assert expert_ids.freeze_tagged(rel("v2-test", "v2"), repo)


def test_a_sealed_test_no_plan_names_stays_closed(research):
    repo, _ = research
    with pytest.raises(paper_plans.NoPlan, match="v3-test"):
        expert_ids.freeze_tagged(rel("v3-test", "v3"), repo)
