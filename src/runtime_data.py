"""Fetch the generated artefacts on hosts that keep only the code in git.

GitHub holds the source and small inputs. The covariate stack, trained models and
map products (about 1.35 GB) live in a public Hugging Face dataset instead, because
they are generated and too large for the repository.

Local runs are untouched: the artefacts are already on disk, so nothing is
downloaded unless the host explicitly asks for it. Streamlit Community Cloud does
that with an app secret called ``data_repo``; for a manual check, set the
environment variable ``LSM_DATA_REPO`` to the same value.

    data_repo = "Kulwant-singh/landslide-susceptibility-data"
"""
from __future__ import annotations

import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "runtime_manifest.json"
LOCK = ROOT / ".lsm_data.lock"


def configured_repo() -> str | None:
    """Return the dataset id the host configured, if any.

    Deliberately never guessed: a fresh clone for local development must not
    start downloading a gigabyte because a file was missing.
    """
    value = None
    try:
        import streamlit as st

        value = st.secrets.get("data_repo")
    except Exception:  # no secrets file, or not running under Streamlit
        pass
    return value or os.environ.get("LSM_DATA_REPO") or None


def missing_files() -> list[str]:
    if not MANIFEST.exists():
        return []
    wanted = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return [rel for rel in wanted if not (ROOT / rel).is_file()]


def ensure_runtime_data(show_progress: bool = True) -> None:
    """Download whatever the dashboard needs but this checkout does not have."""
    repo = configured_repo()
    if not repo:
        return
    if not missing_files():
        return

    import streamlit as st
    from filelock import FileLock
    from huggingface_hub import snapshot_download

    try:
        # Streamlit can run the script in more than one session at once on a cold
        # start; the lock keeps them from writing the same files concurrently.
        with FileLock(str(LOCK)):
            missing = missing_files()
            if not missing:
                return
            message = (
                f"Downloading models and covariates ({len(missing)} files, about "
                "1.4 GB, first run only)…"
            )
            with (st.spinner(message) if show_progress else nullcontext()):
                # A flaky link can end a pass early; each retry resumes the
                # unfinished files because snapshot_download verifies what is there.
                last_error: Exception | None = None
                for attempt in range(1, 4):
                    try:
                        snapshot_download(
                            repo_id=repo,
                            repo_type="dataset",
                            local_dir=str(ROOT),
                            allow_patterns=missing,
                            max_workers=4,
                        )
                        last_error = None
                        break
                    except Exception as exc:  # noqa: BLE001 - retried below
                        last_error = exc
                        if attempt < 3:
                            time.sleep(3 * attempt)
                if last_error is not None:
                    raise last_error
    except Exception as exc:  # noqa: BLE001 - surface the real reason in the UI
        st.error(
            f"Could not download the model artefacts from `{repo}`.\n\n"
            f"`{type(exc).__name__}: {exc}`\n\n"
            "Check the app secret `data_repo`, the network connection, then reload."
        )
        st.stop()

    still_missing = missing_files()
    if still_missing:
        st.error(
            f"Download incomplete: {len(still_missing)} of the required files are "
            "still missing. Reload to retry."
        )
        st.stop()
