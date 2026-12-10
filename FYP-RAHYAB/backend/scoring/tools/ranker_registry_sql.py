"""Prints the `model_version` rows (database/schema.sql) for the rankers in models/ranker_manifest.json.

The API saves a result only if every model version in it is active in `model_version` (FR-82), so a ranker
cannot reach students by accident: someone has to register and activate it. This prints the INSERTs with
`active = false`; activating is a separate, deliberate UPDATE after the evaluation report has been reviewed
and the model has been promoted (docs/architecture/ML_RANKER.md). Run from backend/scoring:

    uv run python tools/ranker_registry_sql.py --artifact-base s3://rahyaab-models/rankers/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "models"


def quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def statements(manifest: dict[str, object], artifact_base: str) -> list[str]:
    models = manifest.get("models")
    out = []
    for mode, entry in sorted((models if isinstance(models, dict) else {}).items()):
        out.append(
            "INSERT INTO model_version (id, kind, class_mode, artifact_uri, artifact_sha256, eval_report_uri, active)\n"
            f"VALUES ({quote(entry['model_id'])}, 'ranker', {quote(mode)}, "
            f"{quote(artifact_base + entry['file'])}, {quote(entry['sha256'])}, "
            f"{quote(artifact_base + entry['eval_report'])}, false);"
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifact-base", required=True, help="where the model files are stored, ending in /")
    ap.add_argument("--models", type=Path, default=MODELS)
    args = ap.parse_args()
    manifest = json.loads((args.models / "ranker_manifest.json").read_text(encoding="utf-8"))
    print("\n".join(statements(manifest, args.artifact_base)))


if __name__ == "__main__":
    main()
