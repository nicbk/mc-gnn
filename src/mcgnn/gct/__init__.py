"""Graph-mined contrastive training of a task-conditioned memory policy (stage A).

The design is the user's (features/graph-contrastive-training/index.md, the
canonical record; decisions U1-U47). Modules, in the order the pipeline runs:

- ``data``: the 60 s windows, the dataset of 5 Hz steps and each step's goal;
- ``trajectory``: the frozen trajectory encoder (U8-U11, U35, U36);
- ``graph``: instances, HDBSCAN-soft hubs and time edges (U2-U7, U29, U30, U45);
- ``walks``: node2vec walks on the instance level (U12, U31, U44);
- ``embedding``: the node encoder and its contrastive objective (U13-U16, U34, U43);
- ``pairs``: origins and partners for policy training (U17-U19, A2);
- ``policy``: the memory policy (U20, U21, U38) and its training (U24-U26, U40);
- ``live``: the policy in the online evaluation (U46).
"""
