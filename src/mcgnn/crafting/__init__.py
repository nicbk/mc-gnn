"""The relational crafting experiment (features/relational-crafting/index.md).

Modules, in pipeline order:

- ``layout``: the crafting table GUI's slots: ids, roles, pixel centres, crops;
- ``parse``: a scripted episode's clicks → move-edge decisions (C5);
- ``episodes``: the dataset's episodes (which are kept, the split, task texts);
- ``frames`` and ``features``: decision frames → slot crops → DINO vectors;
- ``graph``: a decision state → nodes and typed edges (C6);
- ``arms``: the five policies (C8); ``train``: behaviour cloning;
- ``executor``, ``task``, ``oracle``, ``evaluate``: the simulator side.
"""
