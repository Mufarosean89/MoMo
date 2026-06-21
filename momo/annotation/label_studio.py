"""Label Studio integration for MoMo.

Manages the full annotation lifecycle:
1. **Export** — Push unreviewed scripts from the MoMo corpus to Label Studio
2. **Annotate** — Native speakers review and rate scripts via the Label Studio UI
3. **Import** — Pull annotations back and update the database

Label Studio is expected to be running at ``http://localhost:8080`` (or the URL
specified via the ``LABEL_STUDIO_URL`` environment variable).

The default Docker Compose setup is at ``docker/label-studio/docker-compose.yml``.

Usage::

    # One-time: configure the Label Studio project (creates labelling config)
    label-studio configure

    # Export scripts awaiting review
    label-studio export --language sw

    # After annotations are complete, import results
    label-studio import

    # Export only scripts with draft status
    label-studio export --review-status draft
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any, cast

import requests

from momo.corpus.db.connection import get_session
from momo.corpus.db.models import ScriptModel
from momo.corpus.db.repository import CorpusRepository

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

DEFAULT_LABEL_STUDIO_URL = os.environ.get("LABEL_STUDIO_URL", "http://localhost:8080")
DEFAULT_API_TOKEN = os.environ.get("LABEL_STUDIO_API_TOKEN", "")
DEFAULT_PROJECT_TITLE = "MoMo Threat Corpus — Native Speaker Review"

# ── Label Studio XML labelling config ─────────────────────────────────────────

LABELLING_CONFIG = """
<View>
  <Style>
    .review-header {{ font-size: 16px; font-weight: bold; margin-bottom: 8px; }}
    .script-block {{ background: #f5f5f5; padding: 16px; border-radius: 8px; margin-bottom: 12px; }}
    .variant-block {{ background: #fafafa; padding: 12px; margin: 4px 0; border-left: 3px solid #ddd; }}
    .red-flag {{ color: #d32f2f; font-weight: bold; }}
    .meta {{ color: #666; font-size: 14px; margin-bottom: 4px; }}
  </Style>

  <Header value="MoMo: Threat Script Review" />

  <!-- Metadata -->
  <View style=".meta">
    <Header value="Script Metadata" size="4" />
    <Text name="script_id" value="$script_id" />
    <Text name="language" value="Language: $language" />
    <Text name="attack_type" value="Attack type: $attack_type" />
    <Text name="network" value="Network: $network" />
    <Text name="victim_persona" value="Target persona: $victim_persona" />
    <Text name="socioeconomic_hook" value="Hook: $socioeconomic_hook" />
    <Text name="red_flags" value="Red flags: $red_flags" />
  </View>

  <View style=".script-block">
    <Header value="Canonical Script" size="4" />
    <Text name="canonical_script" value="$canonical_script" />
  </View>

  <!-- Variants -->
  <View name="variants_block" visibleWhen="variants != ''">
    <Header value="Variants" size="4" />
    <Text name="variants" value="$variants" />
  </View>

  <Header value="Review Criteria" size="4" />

  <!-- Criterion 1: Idiomatic Authenticity -->
  <View>
    <Header value="1. Idiomatic Authenticity" size="5" />
    <Text value="Does the phrasing sound natural to a native speaker?" />
    <Choices name="idiomatic_authenticity" toName="canonical_script" choice="single" showInLine="true">
      <Choice value="Authentic" />
      <Choice value="Mostly natural" />
      <Choice value="Somewhat artificial" />
      <Choice value="Clearly translated / inauthentic" />
    </Choices>
  </View>

  <!-- Criterion 2: Sociolinguistic Register -->
  <View>
    <Header value="2. Sociolinguistic Register" size="5" />
    <Text value="Is the register appropriate for the scenario (formal vs. street)? Would a real fraudster use this language?" />
    <Choices name="register_appropriateness" toName="canonical_script" choice="single" showInLine="true">
      <Choice value="Appropriate" />
      <Choice value="Mostly appropriate" />
      <Choice value="Slightly off" />
      <Choice value="Inappropriate register" />
    </Choices>
  </View>

  <!-- Criterion 3: Real-world plausibility -->
  <View>
    <Header value="3. Real-world Plausibility" size="5" />
    <Text value="Would this attack actually work in the target market?" />
    <Choices name="plausibility" toName="canonical_script" choice="single" showInLine="true">
      <Choice value="Highly plausible" />
      <Choice value="Plausible" />
      <Choice value="Somewhat plausible" />
      <Choice value="Implausible" />
    </Choices>
  </View>

  <!-- Criterion 4: Red flag accuracy -->
  <View>
    <Header value="4. Red Flag Accuracy" size="5" />
    <Text value="Are the listed red flags correct? Are any missing?" />
    <Choices name="red_flag_accuracy" toName="canonical_script" choice="single" showInLine="true">
      <Choice value="Accurate and complete" />
      <Choice value="Mostly accurate" />
      <Choice value="Some inaccuracies" />
      <Choice value="Inaccurate" />
    </Choices>
  </View>

  <!-- Overall decision -->
  <View>
    <Header value="Overall Decision" size="4" />
    <Choices name="review_decision" toName="canonical_script" choice="single" showInLine="true" required="true">
      <Choice value="Approved" />
      <Choice value="Approved with minor edits" />
      <Choice value="Needs revision" />
      <Choice value="Reject — not realistic" />
    </Choices>
  </View>

  <!-- Notes -->
  <View>
    <Header value="Reviewer Notes" size="4" />
    <TextArea name="reviewer_notes" toName="canonical_script" placeholder="Enter any suggestions, corrections, or comments…" rows="4" />
  </View>
</View>
"""


# ── Configuration ─────────────────────────────────────────────────────────────


@dataclass
class AnnotationConfig:
    """Configuration for Label Studio connection and project settings."""

    base_url: str = DEFAULT_LABEL_STUDIO_URL
    api_token: str = DEFAULT_API_TOKEN
    project_title: str = DEFAULT_PROJECT_TITLE
    project_description: str = (
        "Native-speaker review of mobile-money fraud threat scripts across "
        "Swahili, Wolof, and Hausa. Each task presents a fraud scenario for "
        "the reviewer to evaluate on authenticity, register, plausibility, "
        "and red-flag accuracy."
    )


# ── Label Studio API client ───────────────────────────────────────────────────


class LabelStudioClient:
    """Minimal HTTP client for the Label Studio API.

    Handles authentication, project CRUD, task import/export, and annotation
    retrieval.  Uses the Label Studio JSON API (not the SDK).
    """

    def __init__(self, config: AnnotationConfig | None = None) -> None:
        self.config = config or AnnotationConfig()
        self._session = requests.Session()
        self._session.headers.update(
            {"Authorization": f"Token {self.config.api_token}"}
        )

    # ── Health check ──────────────────────────────────────────────────────

    def health_check(self) -> bool:
        """Check if Label Studio is reachable."""
        try:
            resp = self._session.get(f"{self.config.base_url}/api/health", timeout=5)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    # ── Project management ────────────────────────────────────────────────

    def get_or_create_project(self) -> dict[str, Any]:
        """Find an existing MoMo project or create one.

        Returns the project dict from the Label Studio API.
        """
        projects = self._list_projects()
        for p in projects:
            if p.get("title") == self.config.project_title:
                logger.info("Found existing Label Studio project: %s", str(p["id"]))
                return p

        logger.info("Creating new Label Studio project: %s", self.config.project_title)
        return self._create_project()

    def _list_projects(self) -> list[dict[str, Any]]:
        resp = self._session.get(f"{self.config.base_url}/api/projects")
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        return cast(list[dict[str, Any]], data.get("results", []))

    def _create_project(self) -> dict[str, Any]:
        payload = {
            "title": self.config.project_title,
            "description": self.config.project_description,
            "label_config": LABELLING_CONFIG,
        }
        resp = self._session.post(
            f"{self.config.base_url}/api/projects",
            json=payload,
        )
        resp.raise_for_status()
        return cast(dict[str, Any], resp.json())

    def update_label_config(self, project_id: int) -> dict[str, Any]:
        """Update the labelling configuration for an existing project."""
        resp = self._session.patch(
            f"{self.config.base_url}/api/projects/{project_id}",
            json={"label_config": LABELLING_CONFIG},
        )
        resp.raise_for_status()
        return cast(dict[str, Any], resp.json())

    # ── Task management ───────────────────────────────────────────────────

    def export_tasks(
        self,
        tasks: list[dict[str, Any]],
        project_id: int,
    ) -> list[dict[str, Any]]:
        """Push tasks (scripts) to Label Studio for annotation.

        Parameters
        ----------
        tasks:
            List of task dicts in Label Studio format.
        project_id:
            Target project ID.

        Returns
        -------
        list[dict]
            The created tasks from the API response.
        """
        resp = self._session.post(
            f"{self.config.base_url}/api/projects/{project_id}/import",
            json=tasks,
        )
        resp.raise_for_status()
        return cast(list[dict[str, Any]], resp.json())

    def get_annotations(
        self,
        project_id: int,
        completed_only: bool = True,
    ) -> list[dict[str, Any]]:
        """Retrieve all annotations for a project.

        Parameters
        ----------
        project_id:
            Project ID.
        completed_only:
            If True, only return tasks with completed annotations.

        Returns
        -------
        list[dict]
            Annotated tasks with their annotation data.
        """
        params: dict[str, str | int] = {"project": project_id}
        if completed_only:
            params["state"] = "finished"

        resp = self._session.get(
            f"{self.config.base_url}/api/tasks",
            params=params,
        )
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        return cast(list[dict[str, Any]], data.get("results", []))

    def task_count(self, project_id: int) -> int:
        """Get the total number of tasks in a project."""
        resp = self._session.get(
            f"{self.config.base_url}/api/tasks",
            params={"project": project_id, "page_size": 1},
        )
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        return cast(int, data.get("total_count", 0))

    def annotation_count(self, project_id: int) -> int:
        """Get the number of completed annotations in a project."""
        params: dict[str, str | int] = {
            "project": project_id,
            "state": "finished",
            "page_size": 1,
        }
        resp = self._session.get(
            f"{self.config.base_url}/api/tasks",
            params=params,
        )
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        return cast(int, data.get("total_count", 0))


# ── Export: Corpus → Label Studio ─────────────────────────────────────────────


class AnnotationExporter:
    """Exports threat scripts from the MoMo database to Label Studio."""

    def __init__(
        self,
        db_url: str | None = None,
        ls_client: LabelStudioClient | None = None,
    ) -> None:
        self.db_url = db_url
        self.ls_client = ls_client or LabelStudioClient()

    def export(
        self,
        language: str | None = None,
        network: str | None = None,
        attack_type: str | None = None,
        review_status: str | None = "draft",
        limit: int | None = None,
    ) -> int:
        """Export filtered scripts to Label Studio as annotation tasks.

        Parameters
        ----------
        language:
            Optional language filter (``sw``, ``wo``, ``ha``).
        network:
            Optional network filter.
        attack_type:
            Optional attack type filter.
        review_status:
            Review status filter (default ``\"draft\"``). Set to ``None``
            to export all.
        limit:
            Maximum number of tasks to export.

        Returns
        -------
        int
            Number of tasks exported.
        """
        if not self.ls_client.health_check():
            logger.error(
                "Label Studio is not reachable at %s. "
                "Start it with: cd docker/label-studio && docker compose up -d",
                self.ls_client.config.base_url,
            )
            return 0

        # Get or create project
        project = self.ls_client.get_or_create_project()
        project_id: int = int(project["id"])
        logger.info("Using Label Studio project ID: %d", project_id)

        with get_session(url=self.db_url) as session:
            repo = CorpusRepository(session)
            models = repo.list_scripts(
                language=language,
                network=network,
                attack_type=attack_type,
                review_status=review_status,
                limit=limit,
            )

            if not models:
                logger.warning("No scripts found matching the given filters.")
                return 0

            tasks = [self._model_to_task(m) for m in models]

        created = self.ls_client.export_tasks(tasks, project_id)
        logger.info(
            "Exported %d scripts to Label Studio (project %d)",
            len(created),
            project_id,
        )
        return len(created)

    @staticmethod
    def _model_to_task(model: ScriptModel) -> dict[str, Any]:
        """Convert a ScriptModel to a Label Studio task dict."""
        try:
            red_flags_list = json.loads(model.red_flags) if model.red_flags else []
        except (json.JSONDecodeError, TypeError):
            red_flags_list = []

        variants_text = "\n\n".join(
            f"Variant {v.variant_order + 1}: {v.variant_text}"
            for v in sorted(model.variants, key=lambda x: x.variant_order)
        ) if model.variants else ""

        return {
            "data": {
                "script_id": model.id,
                "language": model.language.upper(),
                "attack_type": model.attack_type.replace("_", " ").title(),
                "network": model.network.title(),
                "victim_persona": model.victim_persona.replace("_", " ").title(),
                "socioeconomic_hook": model.socioeconomic_hook.replace("_", " ").title(),
                "red_flags": ", ".join(rf.replace("_", " ") for rf in red_flags_list),
                "canonical_script": model.canonical_script,
                "variants": variants_text,
                "review_status": model.review_status,
            },
            "meta": {
                "db_id": model.id,
            },
        }


# ── Import: Label Studio → Database ───────────────────────────────────────────


class AnnotationImporter:
    """Imports annotations from Label Studio back into the MoMo database."""

    def __init__(
        self,
        db_url: str | None = None,
        ls_client: LabelStudioClient | None = None,
    ) -> None:
        self.db_url = db_url
        self.ls_client = ls_client or LabelStudioClient()

    def import_annotations(
        self,
        dry_run: bool = False,
        reviewer_id: str | None = None,
    ) -> dict[str, Any]:
        """Pull completed annotations from Label Studio and update the database.

        Parameters
        ----------
        dry_run:
            If True, log what would be updated without modifying the DB.
        reviewer_id:
            Optional reviewer identifier to assign.  If not provided,
            the Label Studio annotator ID is used.

        Returns
        -------
        dict
            Summary of the import operation.
        """
        if not self.ls_client.health_check():
            logger.error(
                "Label Studio is not reachable at %s",
                self.ls_client.config.base_url,
            )
            return {"status": "error", "message": "Label Studio unreachable"}

        project = self.ls_client.get_or_create_project()
        project_id = project["id"]

        tasks = self.ls_client.get_annotations(project_id, completed_only=True)
        if not tasks:
            logger.info("No completed annotations found.")
            return {"status": "ok", "updated": 0, "skipped": 0}

        updated = 0
        skipped = 0
        errors = []

        with get_session(url=self.db_url) as session:
            repo = CorpusRepository(session)

            for task in tasks:
                db_id = task.get("meta", {}).get("db_id")
                if not db_id:
                    skipped += 1
                    continue

                script = repo.get_script(db_id)
                if script is None:
                    logger.warning("Script %s not found in database, skipping", db_id)
                    skipped += 1
                    continue

                # Extract annotation results
                annotations = task.get("annotations", [])
                if not annotations:
                    skipped += 1
                    continue

                # Use the latest completed annotation
                annotation = annotations[-1]
                result = annotation.get("result", [])
                reviewer_ident = reviewer_id or annotation.get(
                    "completed_by", "label-studio-user"
                )

                if dry_run:
                    logger.info(
                        "[DRY RUN] Would update %s: reviewer=%s, decisions=%s",
                        db_id,
                        reviewer_ident,
                        self._extract_decisions(result),
                    )
                    continue

                # Update the database
                try:
                    decisions = self._extract_decisions(result)

                    # Update in-place via the ORM model
                    script.review_status = "reviewed"
                    script.reviewer_id = reviewer_ident

                    # Append reviewer notes if present
                    notes_parts = []
                    if script.notes:
                        notes_parts.append(script.notes)
                    if decisions.get("reviewer_notes"):
                        notes_parts.append(
                            f"Label Studio notes: {decisions['reviewer_notes']}"
                        )
                    script.notes = " | ".join(notes_parts) if notes_parts else None

                    session.flush()
                    updated += 1
                    logger.info("Updated %s with review from %s", db_id, reviewer_ident)

                except Exception as exc:
                    logger.error("Failed to update %s: %s", db_id, exc)
                    errors.append({"id": db_id, "error": str(exc)})

        return {
            "status": "ok",
            "updated": updated,
            "skipped": skipped,
            "errors": errors,
            "dry_run": dry_run,
        }

    @staticmethod
    def _extract_decisions(
        result: list[dict[str, Any]],
    ) -> dict[str, str]:
        """Extract review decisions from a Label Studio annotation result."""
        decisions = {}
        for item in result:
            if isinstance(item, dict):
                value = item.get("value", {}) or {}
                choices = value.get("choices", [])
                if choices:
                    # Determine which field this corresponds to
                    from_name = item.get("from_name", "")
                    decisions[from_name] = choices[0] if choices else ""
                text_area = value.get("text", [])
                if text_area:
                    decisions["reviewer_notes"] = text_area[0] if text_area else ""
        return decisions


# ── Convenience: configure project ────────────────────────────────────────────


def configure_project(
    base_url: str | None = None,
    api_token: str | None = None,
) -> dict[str, Any]:
    """Create or update the MoMo project in Label Studio.

    This sets up the labelling configuration with the correct XML schema.

    Returns the project dict.
    """
    config = AnnotationConfig(
        base_url=base_url or DEFAULT_LABEL_STUDIO_URL,
        api_token=api_token or DEFAULT_API_TOKEN,
    )
    client = LabelStudioClient(config)
    if not client.health_check():
        raise ConnectionError(
            f"Label Studio not reachable at {config.base_url}. "
            "Start it with: cd docker/label-studio && docker compose up -d"
        )
    return client.get_or_create_project()


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="MoMo Label Studio annotation manager",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # configure
    config_parser = sub.add_parser("configure", help="Setup/reconfigure Label Studio project")
    config_parser.add_argument("--url", default=DEFAULT_LABEL_STUDIO_URL)
    config_parser.add_argument("--token", default=DEFAULT_API_TOKEN)

    # export
    export_parser = sub.add_parser("export", help="Export scripts to Label Studio")
    export_parser.add_argument("--language", help="Filter by language code")
    export_parser.add_argument("--network", help="Filter by network")
    export_parser.add_argument("--attack-type", help="Filter by attack type")
    export_parser.add_argument(
        "--review-status", default="draft", help="Review status filter (default: draft)"
    )
    export_parser.add_argument("--limit", type=int, help="Max tasks to export")
    export_parser.add_argument("--db-url", help="Database URL")

    # import
    import_parser = sub.add_parser("import", help="Import annotations from Label Studio")
    import_parser.add_argument("--reviewer-id", help="Reviewer identifier")
    import_parser.add_argument("--dry-run", action="store_true", help="Preview only")
    import_parser.add_argument("--db-url", help="Database URL")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s [%(name)s] %(message)s",
    )

    if args.command == "configure":
        project = configure_project(base_url=args.url, api_token=args.token)
        print(f"Project configured: ID={project['id']}, title={project['title']}")
        print(f"Project URL: {args.url}/projects/{project['id']}")

    elif args.command == "export":
        client = LabelStudioClient(
            AnnotationConfig(base_url=args.url or DEFAULT_LABEL_STUDIO_URL)
        )
        exporter = AnnotationExporter(db_url=args.db_url, ls_client=client)
        count = exporter.export(
            language=args.language,
            network=args.network,
            attack_type=args.attack_type,
            review_status=args.review_status,
            limit=args.limit,
        )
        print(f"Exported {count} tasks to Label Studio")

    elif args.command == "import":
        client = LabelStudioClient(
            AnnotationConfig(base_url=args.url or DEFAULT_LABEL_STUDIO_URL)
        )
        importer = AnnotationImporter(db_url=args.db_url, ls_client=client)
        result = importer.import_annotations(
            dry_run=args.dry_run,
            reviewer_id=args.reviewer_id,
        )
        print(f"Import complete: updated={result['updated']}, skipped={result['skipped']}")
        if result.get("errors"):
            print(f"Errors: {len(result['errors'])}", file=sys.stderr)
