# Experiments 5, 5a: the Same Tokens, Told the Graph's Structure (`gps_structure`)

Parent: [index.md](./index.md). Code: `src/mcgnn/fabrics/graph.py` (mode `structure`),
`src/mcgnn/graphs/structure.py`.

- **Trained at:** `316179d`.
- **Experiment:** "experiment 2's graph transformer told the graph's structure (local message
  passing, structural encodings, attention biases)".
- **Decided** (user, 2026-11-03):
  - "a graph transformer, the same as 2's, told the structure. A GAT is not used";
  - local conv `GINEConv`;
  - "random-walk return probabilities, Laplacian eigenvectors, shortest-path distance and
    direction biases, and Graphormer's path encoding; all only in experiment 5".
- **The concrete settings** below are the agent's interpretation 5, awaiting review.

**Identical to experiment 2** in its tokens, their starting vectors, graph tables and text
vectors (the tables are rebuilt with encodings and checked equal in every other array). It
differs only in what follows.

## The token graph

- **Every encoding is computed on the token graph:**
  - each edge token is joined to its source token and its target token;
  - the screen token is joined through its edge tokens;
  - the graph is treated as undirected for the walks, the Laplacian and the distances.
- **Bipartite:** the token graph alternates vertex, edge token, vertex.

## 1. Local conv: `GINEConv` in every round (Hu et al., ICLR 2020)

```
x'_i = MLP( x_i + Σ_{j ∈ N(i)} ReLU( x_j + Lin(e_ji) ) ),   MLP = Linear(512→512) → ReLU → Linear(512→512)
```

- **Formula:** from PyG 2.8.0's source, with ε = 0 (not trained).
- **Edges:** every incidence, in both directions (source → edge token, edge token → target,
  and their reverses).
- **`e_ji`:** a learned vector for each of these 4 directions.
- **Placement:** the conv's output goes through GPSConv's step 1 (residual + LayerNorm) and is
  summed with the global attention's ([gps-blocks.md](./gps-blocks.md)).

## 2. Per-token encodings, added to each token's starting vector

| Encoding | Values | How |
|---|---|---|
| Random-walk return probabilities (Dwivedi et al., ICLR 2022) | 16: steps 2, 4, …, 32 | PyG `AddRandomWalkPE`; odd steps are always 0 on a bipartite graph |
| Laplacian eigenvectors | 8 | of the symmetric normalised Laplacian (PyG `get_laplacian`, then `eigh`), the 8 with the smallest non-zero eigenvalues; zeros if fewer |
| Their eigenvalues | 8 | as above |

```
x_i ← x_i + MLP_enc([rw_i ; lap_i ; λ]),   MLP_enc = Linear(32 → 512) → ReLU → Linear(512 → 512)
```

- **Sign flips:** eigenvector signs are flipped at random per graph in training (draws from
  torch's default generator), and not at evaluation.

## 3. Attention bias on the global attention

The bias is per head, added to the scores before the softmax, and the same in all 4 rounds
(Graphormer, Ying et al., NeurIPS 2021):

```
bias_ij^head = b_dist[ SPD(i, j) ] + b_dir[ direction(i, j) ] + mean_{k ≤ 4 edge tokens on the shortest path} ( w_k^head · x_{edge_k} )
```

- **SPD buckets:** 0 … 8 token-graph hops (4 hops of the original graph), "longer" and
  "unreachable" (11 buckets).
- **Direction:** 5 cases. One is "none"; the other four apply between a node and an edge token
  it is incident to: source-to-its-edge, edge-to-its-target, and the two reverses.
- **Path encoding:** the edge tokens on the pair's shortest path, up to 4. Each hop has its own
  learned weight vector per head, `path_weight = Linear(512 → 4·8)`, applied to the edge
  token's starting vector; the results are averaged over the path.

## 4. Bias on reading the patches (`PatchReader`)

```
read_bias_{i,p}^head = b_screen[ SPD(i, screen) ] + 1[i is a slot's object or its slot link, p under that slot] · b_slot^head
```

## Per round

```
4 × {
    x = BiasedGPSConv(x, GINEConv, attn_bias)     # W = 5,688
    x = PatchReader(x, memory, read_bias)
}
step vector = x[action]
```

- **Narrower MLP:** 5,688 against experiment 2's 6,531, so the structure's parameters keep the
  count matched.
- **Views:** 5 reads `full`, 5a reads `commands`.

## Implementation details (checked in `graphs/structure.py`, 2026-11-12)

- **What is on the token graph:**
  - Vertices are the action, the screen, Qwen's nodes and every edge token.
  - Every edge (Qwen's, screen → node, the slot links, node → action) becomes an edge token
    joined to its two ends.
  - The 576 patches are **not** on the token graph.
- **Random walk:**
  - PyG `AddRandomWalkPE(walk_length=32)` on the undirected token graph;
  - columns 2, 4, …, 32 are kept.
- **Laplacian:**
  - `numpy.linalg.eigh` of the symmetric normalised Laplacian;
  - eigenvalues ≤ 1e-6 are dropped (one per connected component), and the 8 smallest left
    are kept;
  - the 8 eigenvalues are the same on every token of a step;
  - fewer than 8 are padded with zeros;
  - an isolated token, e.g. the screen when Qwen linked nothing to vision and named no slot,
    gets eigenvalue 1, with an eigenvector that is 1 on that token and 0 elsewhere: PyG's
    `get_laplacian` puts 1 on the diagonal of every vertex, edges or not;
  - a repeated eigenvalue (it occurs; e.g. 1.0 twice in a 10-token step) makes the choice of
    eigenvectors within it arbitrary, set by the solver.
- **Shortest paths:**
  - breadth-first search from every token; where several shortest paths exist, the first
    found is used;
  - the path's edge tokens, including an endpoint that is itself an edge token, are listed
    from the start, and the first 4 are kept.
- **Inputs to the path bias:** it reads the edge tokens' starting vectors before the encodings
  are added. All biases are computed once per step and reused in all 4 rounds.
- **The read bias by distance to the screen** is the same for all 576 patches; the slot bias
  then picks out the patches under the token's slot.

## The known-answer test (`tests/test_fabrics.py`)

"attack → sheep, avoid → zombie" against the swapped wiring:

- experiment 2's fabric gives identical outputs for the two;
- experiment 5's does not.

## Parameters

| Part | Parameters |
|---|---|
| 4 × global attention | 4,202,496 |
| 4 × MLP (W = 5,688) | 23,322,848 |
| 4 × `GINEConv` | 3,151,872 |
| 4 × `PatchReader` | 4,206,592 |
| `text_proj`, `type_proj` | 524,800 each |
| `MLP_enc` | 279,552 |
| `path_weight` | 16,384 |
| LayerNorms (3 per round) | 12,288 |
| direction vectors, biases, `kind_embed`, `offset_proj`, learned vectors | 7,392 |
| **fabric** | **36,249,024** |
