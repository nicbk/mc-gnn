"""E5's closed-loop evaluation on a Colab GPU runtime, beside the Modal path (user, 2026-10-16).

The same evaluation script as Modal's (``python -m mcgnn.stages.evaluate``,
under ``xvfb-run``), the same trials, worlds, seeds, key inputs and record
fields; what differs is where things run:

- **Qwen** answers from a server on the same machine
  (``system2_server``), in its own virtual environment with Modal's vLLM
  version, instead of Modal's Qwen container; the evaluation reaches it
  through ``stages.evaluate._LocalSystem2``.
- **Simulators, encoder and policy** run in a second virtual environment
  pinned to the versions Modal's evaluation image recorded (``install``).
- **Inputs** (the trained policy, its record, the graph table) are fetched
  from the Modal Volume, Qwen's pinned snapshot from the Hugging Face Hub
  (``fetch``).
- **Results** are written locally and copied to Google Drive as they land,
  so a session that ends mid-run resumes from the trials already finished
  (``run``).

Modules: ``paths`` (where everything lives), ``install`` (the two
environments and the game engine), ``fetch`` (inputs), ``system2_server``
(Qwen), ``run`` (one evaluation, end to end). The notebook
``notebooks/e5_eval_colab.ipynb`` drives them.

This package imports nothing heavy at import time: ``install`` runs in
Colab's own Python, ``system2_server`` in the vLLM environment and ``run`` in
the simulator environment.
"""
