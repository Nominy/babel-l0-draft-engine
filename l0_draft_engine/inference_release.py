from __future__ import annotations
import json
from pathlib import Path

RELEASE = json.loads(Path(__file__).with_name("inference_release.json").read_text(encoding="utf-8"))
RELEASE_ID = RELEASE["id"]
RELEASE_HEADER = "X-Babel-Inference-Release"
RELEASE_HEADERS = {RELEASE_HEADER: RELEASE_ID}


def upgrade_detail():
    return {"code": "update-required", "detail": "Update Babel Gold Drafting and reload the task before running inference.",
            "requiredRelease": RELEASE_ID, "minimumExtensionVersion": RELEASE["minimumExtensionVersion"]}
