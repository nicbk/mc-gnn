"""Frozen configs, one module per pipeline stage.

A stage's cache key hashes its config's values *and* the source of every
package module the stage imports (``mcgnn.runs.stage_sources``). Keeping each
stage's config in its own module means editing one stage's config does not
change another stage's key, e.g. a training hyperparameter never forces
features to be extracted again. An ablation is one ``dataclasses.replace``
away from its baseline (research/experiment-tracking/run-records-and-caching.md).
"""
