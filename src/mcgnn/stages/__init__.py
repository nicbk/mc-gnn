"""Pipeline stages: prepare clips → extract features → train → evaluate.

Each stage is a plain function over paths on the Modal Volume, so it can be
tested without Modal. ``mcgnn.modal_app`` wraps them as Modal functions.
"""
