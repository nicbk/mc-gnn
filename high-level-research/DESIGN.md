# Minecraft Agent Research

## Overview

This is a research project to explore building autonomous Minecraft agents.
Below are a list of high-level features that are needed:

* A well-defined interface through which a Minecraft agent can perceive the Minecraft world and also act in it.
Furthermore, we are exploring state of the art VLA architectures which perceive video data directly and may output keyboard and mouse actions (similar feature input and control as what a human would expect).
This does not exclude other input features and other control mechanisms that a particular model may use, but this general interface will be what many of experimental VLAs expect.
* A well-defined experimental interface to run Minecraft agent benchmark suites, as well as the ability to run current state of the art Minecraft VLA or agent benchmarks (MineDojo is an example).
* Must implement a way to efficiently run a Minecraft client in order to allow for VLA operation and also to compute benchmarks.
    * Speed and efficiency of experimentation is also important here.
    For example, parallelization of Minecraft simulations may be beneficial.
* Must implement a way to efficiently train a VLA architecture.
I prefer using PyTorch as the underlying deep learning framework.
* For both training and inference tasks, we will need to research and decide on what infrastructure to use to accomplish these tasks.
We will need access to GPUs that have sufficient bandwidth and throughput in order to run training and inference jobs.
I don't mind renting these services through cloud providers, but we should find cost effective options.
Furthermore, we will need to decide upon how the workflow will work for experimentation, so that I can initiate and monitor jobs from my laptop and then collect experimental results through a low-friction pipeline.
* We will need the ability to train the given VLA architectures on common high-quality/high-quantity Minecraft training data using the aforementioned infrastructure setup.
Example datasets include but are not limited to MineRL and VPT.
* I have a fairly low budget for running experiments (e.g. maximum $50).
I've already limited the set of architectures and experiments to those that I can feasibly train using e.g. < $3-5 dollars per training iteration: for instance, we can use pre-trained world-models for environment perception (such as an open-source VL-JEPA checkpoint), pre-trained LLMs or VLMs for reasoning (e.g. Qwen3.6).
That is, the focus of this research work will then be in building highly effective policies which can be efficiently updated to achieve copmetency in new tasks of increasing time horizon and complexity, and using highly constrained compute/price budgets.
Thus, I am interested in exploring the information routing and control policy learning mechanisms which best connect the sensory perception, reasoning, and output control policy mechanism to achieve competency across tasks in the given benchmarks.
* We should have a tidy way to organize and record experimental runs.
This way we can easily compare baseline methods against each iteration of experimental attempt.

## Course Context: CS 224W

This is the final project for CS 224W (Machine Learning with Graphs).
We will therefore incorporate a significant graph-based (GNN) component into the VLA architecture, to see whether it nets a significant advantage in task performance given the tight budget.
Baseline models will likely use non-GNN architectures, so we will be experimenting with both models that use GNNs and models that don't.

The timeline follows the published course schedule: the proposal is due 2026-10-20, the milestone 2026-11-10, and the final report 2026-12-10 (details in [course-requirements.md](./course-requirements.md)).
The overall scope should therefore be fairly limited: a constrained set of benchmark tasks, a few baselines, and a small number of GNN-based architectures compared against them, not open-ended experimentation.
Candidate GNN architectures will be proposed by me once the baselines and benchmark tasks are known.

This is a project type 1 submission ("real-world application of GNNs": a blog post plus a Google Colab).
We are a team of two; whoever is directing an agent is one of the two team members.
The graded expository writing (proposal, milestone report, blog post) is written by us by hand, so that the explanations are our own.
Agents may write documentation in the code itself (docstrings, comments, notebook cell descriptions), and may supply the results, figures, and tables that the writing draws on.

### Compute

On top of the personal budget above, the course provides Google Cloud credits, which make advanced GPUs (e.g. H200, B200) affordable.
That budget must still be spent economically: each experiment should train on the cheapest reasonable configuration, over a reasonable amount of time.
For now, the total compute spend for the whole project is capped at $135 (raised from $50, decided 2026-10-09, on 2026-10-14: the user approved the agent's estimate of $100–135 for the whole project, read by the agent as a cap at its top), whatever the source of the money.
That is a ceiling, not a target: we want to spend much less, using free compute (e.g. Kaggle and Colab free tiers) wherever it is sufficient.

### Experiment Workflow

The research tools, environments, scripts, and interfaces live in the GitHub repository we develop here.
The Colab notebook invokes the actual experiments with the specified parameters and hyperparameters, and presents what they return (charts, tables, and gameplay video of the agent embedded in the notebook).
Because a training job is expensive (even a couple of dollars cannot be spent on every re-run of a notebook cell), results must be reproducible and cached.
An expensive computation is re-run only when its parameters or hyperparameters change, and sending such a job off requires explicit confirmation.

## Agentic Workflow

We need to be principled in how we do research and implementation of both the codebase and experiments.
Thus, we should establish sane conventions to ensure a maintainable, readable, and extensible codebase.

Thus, as a first stage we need to research how to implement the above constraints specified in the high-level overview section in a `research` folder.

Then, we can map out concrete tasks in a `features` folder.

Then, we can implement features.

Remember that there is an `AGENTS.md` file in the root directory which establish critical agent guidelines to follow.