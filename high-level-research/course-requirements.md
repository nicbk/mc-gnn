# CS 224W Course Requirements

Researched: 2026-10-09.

What the CS 224W (Fall 2026) final project requires, taken from the course's
own pages. These are external constraints on the whole project, alongside
[DESIGN.md](./DESIGN.md). Re-check the sources if anything here is in doubt.
The course may revise them, and the instructions document still carries
some 2025 dates in its body.

## Deadlines

All are due at 11:59pm PT, per the course schedule.

| Deliverable | Due | Share of project grade |
|---|---|---|
| Proposal | Tue 2026-10-20 | 13.33% (4% of course grade) |
| Milestone | Tue 2026-11-10 | 6.67%, credit/no credit (2% of course) |
| Final report | Thu 2026-12-10 | 80% (24% of course grade) |

The project is 30% of the course grade.

## Project Type

The course offers three project types:
1. Real-world application of GNNs: a blog post and a Google Colab.
2. Tutorial on PyG functionality: a blog post and a Google Colab.
3. Implementation of recent research as a PyG pull request: a short blog
   post and the PR.

This project fits **type 1**. The instructions say it is "not enough to
simply apply an existing GNN model to a new dataset". They expect novelty
(a new GNN method for the problem, or a non-trivial improvement), or
comprehensive analyses such as ablations and comparisons between multiple
architectures. The planned GNN-versus-non-GNN comparison is exactly the
second kind.

## What Each Deliverable Must Contain (Type 1)

- **Proposal.** NeurIPS'22 style, about two pages without references, no
  abstract. It lists the group members and covers:
  - Datasets: which ones, and a description of the dataset, task, and
    metric, with citations. Is each dataset public? **Public data is a
    strict requirement.** Why it was chosen.
  - The graph ML model(s) planned, with citations, described with figures
    and equations, and why they suit the data.
- **Milestone.** Must show substantial work. Suggested contents are code for
  data processing and training/evaluation, and a draft report covering
  motivation, data, model design, and metrics.
- **Final submission:**
  - A private draft link to a Medium blog post. It must not be published
    before course review.
  - The Medium account name.
  - A Google Colab.
- **Rubric, 80 points.**
  - The blog post is worth 50 points:
    - motivation and task (10)
    - appropriateness and explanation of the model (10)
    - insights and results (10)
    - figures (10)
    - code snippets (10)
  - The Colab is worth 25 points:
    - correctness and design (15)
    - documentation (10)
  - The account name is worth 5 points.

  Full marks for "insights and results" need *multiple* well-executed
  analyses, e.g. ablations, comparisons between architectures,
  explainability analysis, or performance across data subsets.
- **The Colab** must contain a high-level summary, *all* the code to
  reproduce the blog's results (preprocessing, model definition, and the
  training/evaluation pipeline), and detailed comments per cell.
- **The blog post:**
  - opens with "By …, as part of the Stanford CS224W course project."
  - cites papers as [1], [2]
  - explains the graph ML techniques step by step, for readers who know
    deep learning and PyTorch but not graph ML
  - includes PyG code snippets
  - uses many visuals (GIFs > images > text) with informative captions
  - links the Colab
  - takes about ten minutes to read

## Other Course Facts

- **PyG is expected.** The application project type is framed as
  demonstrating "how GNNs + PyG" solve the problem, and the rubric grades
  PyG code.
- **Group size.** Groups of three are recommended and two are allowed.
  Solo projects are discouraged (the instructions say to see the course
  forum, Ed).
- **Compute.** The course provides a Google Cloud credit coupon, with the
  amount not stated in the instructions. Google also offers $300 in
  credits to new customers. GPU quota must be requested, which "can take a
  few days".
- **Sharing a project with another course** is allowed only under the
  stated conditions, with the split of work declared.

## Consequences for This Project

- **The proposal is due in eleven days.** It needs a public dataset or
  benchmark, a task and metric, and a described GNN model. That pulls
  `benchmarks/`, `datasets/`, and a first pass of `model-architecture/` to
  the front of the research order.
- **Results must be reproducible from a Colab.** The user has decided how:
  the repository holds the infrastructure, and the notebook invokes
  experiments with given parameters and displays their cached results,
  including embedded gameplay video (see DESIGN.md, "Experiment
  Workflow").
- **The blog post is the main graded artifact.** The team writes it by
  hand. Experiment records supply its figures, rollout GIFs, and results
  tables.
- **Course cloud credits** extend the budget to advanced GPUs, though they
  must still be spent economically (see DESIGN.md, "Compute").
  `compute-infrastructure/` should find out what they cover.
- **PyG is effectively the GNN library.**

## Resolved With the User (2026-10-09)

- **Deadlines:** the published course schedule above is the timeline.
- **Team:** two members.
- **Project type:** type 1 (blog post + Colab).

## Sources

- [CS224W course home (Fall 2026)](https://web.stanford.edu/class/cs224w/) —
  schedule and due dates.
- [CS224W Projects page](https://web.stanford.edu/class/cs224w/projects.html) —
  links to the instructions and rubric.
- [CS 224W Project instructions (Fall 2026)](https://docs.google.com/document/d/1DTp6Zek4YX3sIp-Sn6Xnoiexp0fNFYXZ/edit?usp=sharing) —
  project types, deliverables, logistics, compute, and blog guidance.
- [CS 224W Project rubric](https://docs.google.com/document/d/1ge_KFb3BxPFRYFKUy5WrUjRLrgOHEGQxzMYxts_mpS0/edit?usp=sharing) —
  point breakdown and grading criteria.
