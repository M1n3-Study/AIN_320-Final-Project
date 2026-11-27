# Tests

Planned test files, one per engine module (added during implementation):

- `test_config.py`, `test_registry.py`, `test_filters.py`, `test_dedup.py`
- `test_preprocess.py`, `test_store.py`, `test_scoring.py`, `test_engine.py`, `test_unknown.py`, `test_clustering.py`
- `test_mover.py`, `test_activity_log.py`, `test_review.py`
- `test_dataset.py`, `test_trainer.py`, `test_evaluate.py`

Rules: use temporary folders and tiny generated images. Never touch real user folders. Use a fake embedder where possible so tests do not download model weights.
