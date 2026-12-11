# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Added social preview banner (`docs/assets/social-preview.png`) and complete 20-chapter README index with direct GitHub and Google Colab links, topic highlights, and cell statistics.
- Added typed `handson_ml3_notes` notebook utility package (`homl-tools`) providing `sort-counts`, `validate` (JSON schema and local image link integrity), and `stats`.
- Added `pyproject.toml`, `.python-version` (`3.14`), `CONTRIBUTING.md`, `SECURITY.md`, pre-commit hooks, unit and notebook integrity tests with 100% coverage, and GitHub Actions CI across Python 3.11-3.14.

### Changed
- Updated `utils/sort_execution_counts.py` to delegate to `handson_ml3_notes` with strict typing, trailing newline preservation, and check mode support.
- Migrated dependency declarations from `requirements/` to `pyproject.toml` optional extras (`[notebooks]` and `[dev]`).
