"""The proprietary trees stay out of the repository.

The knowledge base, the design docs, the capability ledger, the vendor
references and benchmark run outputs are private. Other branches carry
public benchmark data with a source, licence and checksum per file.
`.gitignore` keeps private files out, and an ignore rule is a promise
that holds right up until somebody runs `git add -f`, or adds a path the
rule does not quite cover, or commits from a tool with its own idea of
what is staged.

None of those leaves a mark anyone would notice in review. This does.
"""

from __future__ import annotations

from ..paths import REPO_ROOT

import hashlib
import json
import shutil
import subprocess

import pytest

REPO = REPO_ROOT

#: Anchored at the repository root, so `packages/memory` is untouched by the
#: rule that hides `memory`.
PRIVATE = (
    "memory",          # the knowledge base: decisions, experiments, mailboxes
    "docs",            # design documents and specifications
    "CAPABILITIES.md",  # the capability ledger
    "supermemory",     # vendored upstream reference, never redistributed
    "pipecat",         # the same
    "reference",       # every upstream reference tree
    "bench-runs",      # run artefacts, which can hold sampled corpus text
)
# This checkout keeps even the benchmark inputs local. Other refs include
# the public dataset release, so check each historical tree separately.
LOCAL_ONLY = (*PRIVATE, "bench-data")


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args],
                          capture_output=True, text=True, check=True).stdout


@pytest.fixture(scope="module", autouse=True)
def in_a_checkout():
    if shutil.which("git") is None or not (REPO / ".git").exists():
        pytest.skip("not a git checkout; nothing to guard")


@pytest.mark.parametrize("path", LOCAL_ONLY)
def test_a_private_tree_is_not_tracked(path):
    tracked = [line for line in git("ls-files", "--", f"{path}").splitlines() if line.strip()]
    assert tracked == [], f"{path} is proprietary and must not be committed: {tracked[:5]}"


@pytest.mark.parametrize("path", PRIVATE)
def test_a_private_tree_has_never_been_committed(path):
    """Untracked today is not enough. A file removed in a later commit is
    still readable in every clone that has the history, so the question is
    whether it was ever there at all."""
    touched = [line for line in git("log", "--oneline", "--all", "--", f"{path}").splitlines() if line.strip()]
    assert touched == [], f"{path} appears in history: {touched[:3]}"


def test_historical_benchmark_inputs_match_their_public_manifest():
    """Check the version of the manifest stored alongside each dataset."""
    revisions = git("log", "--all", "--full-history", "--format=%H", "--", "bench-data").splitlines()
    trees = {row.split()[2] for rev in revisions for row in git("ls-tree", rev, "--", "bench-data").splitlines()}
    for tree in trees:
        paths = set(git("ls-tree", "-r", "-z", "--name-only", tree).split("\0")) - {""}
        listed = json.loads(git("show", f"{tree}:MANIFEST.json"))["files"]
        assert paths - {"MANIFEST.json", "README.md", "prepare.py"} == set(listed)
        for path, entry in listed.items():
            assert entry.get("license") and entry.get("source"), path
            digest = hashlib.sha256()
            with subprocess.Popen(["git", "-C", str(REPO), "cat-file", "blob", f"{tree}:{path}"],
                                  stdout=subprocess.PIPE) as proc:
                assert proc.stdout is not None
                for chunk in iter(lambda: proc.stdout.read(1024 * 1024), b""):
                    digest.update(chunk)
                assert proc.wait() == 0
            assert digest.hexdigest() == entry["sha256"], path


def test_the_ignore_rules_still_cover_them():
    """The rules and this list have to agree, or the next person adds a
    directory beside one of these and it is tracked from its first day."""
    present = [p for p in LOCAL_ONLY if (REPO / p).exists()]
    if not present:
        pytest.skip("none of the private trees exist in this checkout")
    # No "--": check-ignore treats it as a path to test and then matches
    # nothing, which would make this pass while checking absolutely nothing.
    ignored = set(git("check-ignore", *present).split())
    assert set(present) <= {i.rstrip("/") for i in ignored}, \
        f"present but not ignored: {sorted(set(present) - {i.rstrip('/') for i in ignored})}"
