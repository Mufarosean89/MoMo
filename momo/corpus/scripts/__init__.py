"""Canonical threat scripts organized by language.

The raw script files have been moved to ``raw/`` to prevent public exposure
of social engineering attack text.  The builder first attempts to load from
``raw/`` (local development) and falls back to the public-corpus stub or
the access module for CI/public use.

.. important::

   The files in ``raw/`` are gitignored and **must not** be committed to the
   public repository.  See ``SECURITY.md`` for researcher access.
"""
