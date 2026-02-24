import subprocess
from pathlib import Path

WORKSPACE = Path("~/workspace").expanduser()


def list_repos() -> str:
    """List all git repositories in ~/workspace/."""
    try:
        repos = sorted(
            item.name
            for item in WORKSPACE.iterdir()
            if item.is_dir() and (item / ".git").exists()
        )
    except FileNotFoundError:
        return "~/workspace/ directory not found."

    if not repos:
        return "No git repositories found in ~/workspace/."

    return "Available repos in ~/workspace/:\n" + "\n".join(f"- {r}" for r in repos)


def get_github_url(repo: str, branch: str = None) -> str | None:
    """Return the GitHub URL for a repo, optionally a compare link for a branch."""
    repo_path = WORKSPACE / repo
    if not repo_path.exists():
        return None

    try:
        result = subprocess.run(
            ["git", "-C", str(repo_path), "remote", "get-url", "origin"],
            capture_output=True, text=True, timeout=5,
        )
        remote = result.stdout.strip()
    except Exception:
        return None

    if not remote:
        return None

    # Normalize SSH → HTTPS and strip .git suffix
    if remote.startswith("git@github.com:"):
        remote = "https://github.com/" + remote[len("git@github.com:"):]
    if remote.endswith(".git"):
        remote = remote[:-4]

    if branch:
        return f"{remote}/compare/{branch}"
    return remote
