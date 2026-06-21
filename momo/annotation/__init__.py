"""MoMo annotation pipeline — Label Studio integration for native-speaker review.

Provides tools to:
- Export scripts from the MoMo corpus to Label Studio for annotation
- Import annotations (review_status, reviewer_id, notes) back into the database
- Configure Label Studio project with the correct labelling schema
- Manage self-hosted Label Studio instance via Docker Compose

Usage::

    # Export all unreviewed scripts to Label Studio
    python -m momo.annotation.label_studio export --language sw

    # Import annotations back into the database
    python -m momo.annotation.label_studio import

    # Start Label Studio via Docker Compose
    cd docker/label-studio && docker compose up -d
"""

from momo.annotation.label_studio import (
    AnnotationConfig,
    AnnotationExporter,
    AnnotationImporter,
    LabelStudioClient,
    configure_project,
)

__all__ = [
    "AnnotationConfig",
    "AnnotationExporter",
    "AnnotationImporter",
    "LabelStudioClient",
    "configure_project",
]
