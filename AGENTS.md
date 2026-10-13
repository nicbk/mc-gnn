# Agent Guidelines

## Documentation hierarchy and limited context

An agent's context window is limited, and only a small fraction of it can be
used effectively before `context rot` degrades performance. Project
documentation therefore forms a linked hierarchy, rooted at
[index.md](./index.md), rather than one flat pile of docs.

- Start at `index.md` and follow links only into the documents relevant to
  the current task. Do not preemptively read the entire hierarchy.
- When adding documentation, place it at the appropriate level of the
  hierarchy (general/shared guidance higher up, specific/sub-application
  guidance lower down) and link it in from its parent so it is discoverable
  without requiring a full-project search.
- Keep individual documents focused so an agent can pull in only the context
  necessary for its particular task.

## Manage complexity through folder structure

No individual file or module — code or documentation — should be allowed to
grow too large or too complicated. Complexity should instead be distributed
out through the folder structure.

- When a file or module starts covering multiple distinct concerns, or grows
  large enough to hurt readability, split those concerns into their own
  files, or into a subfolder if a concern is itself complex enough to need
  further splitting.
- Prefer a folder of small, focused files (e.g. `topic/index.md` plus
  sibling files, or a module folder with one file per responsibility) over a
  single large file covering the same ground.
- In research code, the usual offender is the training script that also
  builds the environment, defines the model, evaluates, and plots. Each of
  those is its own concern and its own module.
- This mirrors the reasoning in "Documentation hierarchy and limited
  context" above: a folder structure that guides where complexity lives
  makes it possible to pull in only the relevant piece instead of an entire
  large file.

## Re-verify knowledge after compaction

The user may choose to compact context at any time. When this happens, the
agent must detect whether compaction has occurred for any knowledge relevant
to the current task, and if so, refresh that knowledge rather than trust a
summary of it. A summary may not be good enough to do the relevant job.

- As soon as the agent detects that a compaction has occurred, it must
  immediately re-read [AGENTS.md](./AGENTS.md) and [index.md](./index.md) from
  file, and then re-read all associated and informative documentation relevant
  to the current task (following the links from those roots into the specific
  documents the task depends on).
- If the knowledge came from a project document, re-read that document.
- If the knowledge came from the web, search the web again.
- Do this before relying on the knowledge to plan or execute — do not assume
  a post-compaction summary is a sufficient substitute for the original
  source.

## Research over recall

Whenever an agent needs to learn about something — during research, planning,
or implementation — the agent must search the web instead of relying on its
built-in/training knowledge. Built-in knowledge may be stale or wrong
(library APIs, framework versions, best practices, etc. change over time).
Always verify against current sources before acting on it.

- **Prefer primary sources.** For a method, benchmark, dataset, or
  checkpoint, that means the paper, the official repository, and the
  model or dataset card. Blog summaries and forum answers are leads, not
  evidence.
- **Confirm a resource is still usable before planning around it.**
  Checkpoints, datasets, and benchmarks are moved, renamed, relicensed, and
  abandoned. Check that it can still be downloaded, what its license
  permits, its size and format, and whether it still runs against current
  dependencies.
- **A reported number is only meaningful with its protocol.** When recording
  a published result, record the conditions it was measured under (task set,
  episode limits, number of seeds or trials, compute). Numbers measured
  under different protocols are not comparable.

## Read files explicitly, don't assume

Whenever the user asks the agent to read a file (or files), the agent must
actually read the file's contents with a tool rather than rely on
assumptions, memory, or a prior summary of what the file contains.

- This applies even if the agent believes it already knows the file's
  contents from earlier in the conversation — the file may have changed, or
  the prior knowledge may be incomplete or summarized (see "Re-verify
  knowledge after compaction" above for the compaction-specific case).
- Only after reading should the agent reason about or act on the file's
  contents.

## Build on what already exists and is already decided

Before writing new code or docs, work out how the change fits what the
project has already established — both the decisions recorded in the research
hierarchy and the code already in the tree — and build on that foundation
rather than beside it.

- Reuse or extend existing logic, components, and content instead of writing
  a parallel version. Duplication is not merely wasteful: a second
  implementation of something is where the two copies drift out of sync.
- Treat recorded decisions as binding constraints on implementation, not
  background reading. When a foundation has been chosen (a library, a
  pattern, a convention), build the feature on it; do not quietly hand-roll
  an alternative beside it. Doing so fragments the codebase into
  built-from-scratch and adopted-foundation halves that have to be reconciled
  later, and it silently discards the reasoning the decision was made for.
- **This applies most strictly to evaluation and data pipelines.** A new
  method is evaluated through the same harness, and trained from the same
  data pipeline, as the baseline it is compared against. A copy adapted
  for the new method is a second benchmark, and any difference in results
  may come from the copy rather than the method.
- When the established foundation genuinely does not fit the task, that is a
  decision to raise and re-decide with the user (see "Discuss before
  executing"), not to route around silently.

## Record a decision where the next agent will look

A decision that lives only in a conversation is lost at the next
compaction, and the next agent rebuilds the design from whatever the code
happens to do. When the user decides something, write it into the canonical
design document for that work in the same change that implements it. Not
later, and not only in a chat reply or a log entry.

- **Keep one canonical statement of the decided design** per piece of work,
  separate from the discussion behind it: one entry per decision, saying who
  decided it, when, and where it is implemented (or that it is not built
  yet). The discussion and history live elsewhere and link to it.
- **Record an interpretation as an interpretation.** Turning the user's words
  into a concrete mechanism is a choice. Mark it as a proposal until the user
  confirms it. An interpretation recorded under the user's name is how a
  misunderstanding becomes binding, and the code then faithfully implements
  the wrong design.
- **List what nobody decided.** Thresholds, samples, prompt wording and other
  choices the code makes that shape the data are listed as awaiting review,
  never presented as decisions.
- **Read the canonical statement before building on a design.** When code
  and statement disagree, raise it (see "Build on what already exists and is
  already decided").

## Discuss before executing

Whenever the user asks the agent to discuss research or planning, the agent
should discuss the topic with the user and wait for the user to explicitly
tell it to execute before acting on a plan. Do not jump ahead to
implementation during a research/planning discussion.

- Launching anything that costs money is execution, even in the middle of a
  discussion. See "Spending money is a decision" below.

## Graded writing is the team's own

This is a course project by a team of two. The person directing an agent is
one of them. The graded expository writing (the proposal, the milestone
report, and the blog post) is written by the team by hand, so the
explanations are their own.

- **Do not draft graded prose**, even when asked for something "to start
  from", unless the user explicitly asks for that specific text.
- **Supply what the writing draws on:** results, tables, figures, rollout
  videos, accurate facts with sources, and checks of technical claims the
  team has written.
- **Writing in and about the code is in scope:** docstrings, comments,
  README and how-to documentation, research decision records, experiment
  reports, and notebook cell descriptions.

## Spending money is a decision

The project's compute budget is a small personal budget plus course cloud
credits (see [DESIGN.md](./high-level-research/DESIGN.md), "Compute").
Credits are money too: every paid action draws from the budget
irreversibly, so spending is treated like any other hard-to-reverse
action.

- **Ask before every paid launch.** Before starting anything billed (a
  rented GPU, a cloud volume, a paid API), state the estimated cost: rate ×
  expected duration, plus storage and transfer. Then wait for the user's
  explicit go-ahead. Approval covers that job, not the next one.
- **Never pay twice for the same result.** An expensive result is stored
  together with the exact parameters, code version, and seeds that produced
  it. Asking for it again, e.g. re-running a notebook cell, returns the
  stored result. Only a changed input triggers new computation, and then
  only after the go-ahead above. Code that silently recomputes an
  expensive result is a defect, however correct its output.
- **Choose the cheapest configuration that answers the question.** A larger
  GPU is justified by a shorter or cheaper run, not by being available.
  Estimate cost per experiment, not per hour.
- **Every paid job has a hard stop.** It gets a wall-clock limit and shuts
  itself down on success, failure, or hang, so a crashed or stuck job
  cannot keep billing. A job is not finished until it has been confirmed
  that nothing is still running or still being stored.
- **Shake out problems for free first.** Run the same code path locally
  first, with a tiny config and a few steps, so the paid run does not
  discover a typo, a missing file, or an out-of-memory error.
- **Record what each run actually cost** alongside its results, so the
  remaining budget is always known rather than estimated.
- **Watch a paid run's outputs, not just its errors.** A run that is
  computing the wrong thing bills as steadily as a correct one, and raises
  no error.
  - Before launch, write down what the first outputs should look like.
  - While it runs, check every intermediate result against that as soon as
    it lands, without waiting to be asked, and stop the run the moment one
    is off.
  - A stage that feeds a more expensive one is gated in code on checks
    fixed in advance. The downstream stage refuses to start on an input
    that fails them.

## Intercepting a dependency's input makes you its bookkeeper

Whenever this project stops a call, a step, or a signal from reaching a
library it has handed control to, it takes on responsibility for whatever that
input would have done to the library's own state — not just for the visible
behavior it would have caused.

- Before withholding anything, find out **what the dependency resets, and when**.
  The parts of an interface that clean up are as much its contract as the parts
  that act, and they are usually undocumented: they live in the handler you did
  not read because it appeared to do nothing.
- If the input cannot be withheld without stranding state, either **do not
  withhold it** — withhold an earlier one, so nothing starts — or **send the
  input the dependency uses to clean up** (a cancel, a reset, an equivalent).
  Suppressing the visible half and leaving the invisible half is the failure
  mode, and it does not look like a bug where the suppression was written.
- **Where this shows up here.** Environment wrappers are the main case: a
  wrapper that ends an episode early, swallows a `reset()`, or drops or
  repeats actions leaves the simulator and every wrapper beneath it in a
  state they did not expect. Training loops are another. When a
  mixed-precision gradient scaler skips `optimizer.step()` after an
  overflow, a learning-rate scheduler that steps unconditionally runs ahead
  of the optimizer it is meant to follow. PyTorch warns about this, but only
  in the logs.
- Suspect this first when a defect appears *after* a fix that suppressed
  something, especially one reported as "it works, but then something keeps
  happening".

## An order you did not choose is not an order you can rely on

When two pieces of this project's own code answer the same event, draw from
the same shared resource, or run in the same phase, the sequence they run in
is part of the design — and if nothing in the code decides it, it has been
decided by something incidental: which module was imported first, which
worker finished first, which call happened to come earlier in a loop.

- **Prefer removing the ordering question to answering it.** Two consumers
  sharing one stream is an ordering; two consumers each with their own is
  none. Separating them is usually a smaller change than the comment
  explaining which must go first.
- **When an order genuinely has to hold, make the code state it and a test
  assert it** — the registration that must come first, the phase that guarantees
  it, and the reason. "It happens to work" is a coincidence with a commit date.
- **Randomness is this project's commonest case.** A shared random stream
  is consumed in whatever order the code happens to draw from it. Adding
  one augmentation, one sampled log, or one extra environment then silently
  shifts every draw after it, and a "same seed" rerun is no longer the same
  run. Give each consumer its own generator, derived from the run seed.
  Likewise, parallel environments and data-loading workers deliver results
  in completion order unless the code asks for submission order.
- Suspect this whenever behaviour depends on *when* something was set up rather
  than on what it does, and especially when a defect appears only sometimes, or
  only after an unrelated component moved.

## Code that runs elsewhere does not share your state

When a library runs part of your code somewhere else — a subprocess, a forked
worker, a separate JVM, a rented machine — the code you read stops describing
the state that code sees. This project is built on such splits. Vectorized
environments step in subprocesses, the Minecraft client runs as its own
process, data-loading workers are copies of the training process, and
training runs on machines other than the laptop.

- **Do not reason about state from where the code sits in the file.** A
  counter, cache, or curriculum level mutated inside a worker changes a
  copy and never reaches the parent. A random generator forked into N
  workers starts as N copies of one state unless something reseeds it.
  PyTorch reseeds some generators per worker; check which ones for the
  installed version rather than assuming.
- **Fix it at the boundary, not at each call site.** Pass state across the
  boundary explicitly (return values, messages, shared storage, per-worker
  seeding) once. Patching every place that reads it is one fix per call site
  forever, and missing one fails silently.
- **Expect the fix to look redundant.** Per-worker re-seeding or an explicit
  state sync reads as dead code to anyone who has not met the problem,
  which makes it the first casualty of a later cleanup. The comment
  explaining why it is needed is part of the fix.
- **An audit by search only finds the code you wrote.** Libraries start
  their own processes and threads, and no search of this repository will
  list them. Treat "found by grep" as a floor, and confirm at runtime: log
  the worker, process, and seed actually in use.

## An exception list is a map of where a bug cannot be

When a guard already excludes certain cases — inputs, states, tasks, seeds —
those exclusions are precisely where a bug in that guard **cannot** show.
Probing them proves nothing while feeling like a thorough check.

- **Test the complement.** A method checked on the tasks, seeds, or worlds it
  was tuned on has only been checked where it was already made to work. The
  evidence is on held-out ones. A data filter checked by looking at what it
  keeps has not been checked: look at what it drops, and at what it keeps
  that it should not.
- **"Could not reproduce" is a claim about where you looked.** Before concluding
  a report is stale or environment-specific, list what the code already handles
  and check whether every attempt landed inside that list.
- **Beware reaching for a cause that was recently true elsewhere.** A
  recent run of one kind of bug (say, nondeterminism) makes it the reflex
  explanation for the next defect. Measure before attributing.

## A requirement stated as a property can be met without meeting its point

A request phrased as a property — "a higher success rate", "lower loss",
"faster training" — is usually the *description* of a goal someone has
already pictured, not the goal itself. Achieving the property literally
satisfies the words and can miss the whole point, and no acceptance criterion
written in the same terms will catch it.

- **Work out what the property was standing in for**, and achieve that. "Raise
  the success rate on task X" stands for an agent that is competent at X. A
  policy that exploits a quirk in success detection, a bug in the harness, or
  overlap between training and evaluation seeds raises the number and
  delivers nothing.
- **Write acceptance criteria as outcomes, not properties.** "The agent
  completes X on held-out seeds, and its rollouts show it doing so the
  intended way" can be checked against the running system. "Success rate
  above 0.6" can be satisfied by an exploit.
- Suspect this whenever the work feels like a one-line change, whenever the
  change is exactly as large as the sentence that asked for it, and
  whenever a number improves by much more than the change should explain.

## Change one thing per comparison

When evidence is noisy or judged by someone else, the experiment is the
measuring instrument. Examples are a return curve, a success rate over a
handful of seeds, or the user's judgement of rollout behaviour. Changing
several things at once then produces a result that identifies no cause.

- **One variable per comparison, against a fixed baseline.** An improvement
  from three simultaneous changes cannot be attributed. A regression from
  three cannot be debugged. The budget makes this more important, not less:
  a confounded run is money that taught nothing. Prefer small, cheap runs
  that each isolate one change.
- **Rule out what you can first, by deterministic checks**, and say what you
  ruled out. Shape checks, overfitting a single batch, and inspecting a
  decoded batch cost nothing compared with a training run. They leave only
  the genuinely uncertain question for the experiment.
- **Hold back the fallback, even when it would probably also work.**
  Shipping two candidate fixes together may cure the symptom but teaches
  nothing about which one mattered, and that lesson is what the next
  experiment needs.
- **Say plainly what the evidence supports.** A single-seed result is
  preliminary, and an unverified fix is a candidate. Claiming more spends
  the user's trust on a guess.

## A result is only as good as its record

This project's output is comparisons between baselines and successive
experimental iterations (see [DESIGN.md](./high-level-research/DESIGN.md)).
A comparison is only as trustworthy as the records behind both sides. The
tooling is decided in
[research/experiment-tracking/](./research/experiment-tracking/index.md);
this section is the standard that tooling must meet.

- **Every run records enough to reproduce it:** the fully resolved config,
  code version, seeds, dataset and checkpoint versions, library versions,
  hardware, and cost. A result without its record is an anecdote.
- **Compare like with like.** Baseline and candidate share the evaluation
  harness, tasks, seeds, and episode budget. A number copied from a paper
  is a baseline only if its protocol matches (see "Research over recall").
- **Keep training and evaluation apart.** Seeds, worlds, and demonstrations
  used in training never appear in evaluation.
- **Report spread, not just the best case.** Run several seeds where the
  budget allows, and say how many. Never silently report the best seed.
- **Record failures and negative results too.** They stop the next agent
  from paying to rediscover them.

## Code readability and documentation

All code must be highly readable to a human and well documented.

- Favor clear, explicit code over clever or terse constructs, even when a
  more compact alternative exists.
- Document non-obvious logic, intent, and reasoning (comments, docstrings)
  so a future reader — human or agent — doesn't have to reverse-engineer it.
- **Document tensor shapes, dtypes, and units at function boundaries**
  (e.g. `frames: (B, T, H, W, C) uint8`), and name observation and action
  spaces explicitly. A shape mismatch that broadcasts instead of failing is
  one of the commonest silent bugs in ML code.
- When choosing between technologies/approaches, weigh their effect on
  code readability and maintainability as an explicit factor, not just
  functionality or popularity.

## Design interfaces that are simple and pleasant to use

This project's user-facing surfaces are mostly tools for the research team:
- the Colab notebook that drives experiments and presents their results
- the command line that launches and monitors jobs
- config files
- the agent–environment interface
- plots and experiment reports
- any dashboard

Every one must be *designed*, not merely assembled. Meeting the written
requirements is the floor, not the goal. A tool that does everything asked
and is confusing, cluttered, or awkward to operate has failed.

- **Design for the content that will really be there, not the least of it.**
  A plot built against two runs breaks at thirty runs with long names. A
  results table built for three tasks breaks at forty. A log readable at a
  thousand steps is unreadable at ten million. Before building, decide what
  happens with nothing, a typical amount, and *much more than expected*,
  and make the design hold in all three.
- **Establish a visual hierarchy and respect it.** Decide what the reader
  came for and make sure nothing secondary outweighs it. In a report, that
  is the comparison between candidate and baseline. In terminal output, it
  is the result or the error, which must not drown in progress noise.
- **Prefer removing to adding.** Fewer flags, fewer exposed knobs, fewer
  steps. Two ways to launch the same run is one too many.
- **Keep primary actions one step away.** Launching a run, checking its
  status, and fetching its results should each be a single command.
- **Match the primitive to the interaction, not to the plan.** A tool or
  structure named in a plan is a starting suggestion, and plans are written
  before the interaction is understood. If the right behavior fights the
  chosen primitive, that is evidence the primitive is wrong. Raise it and
  change it (see "Build on what already exists and is already decided" for
  when that needs re-deciding with the user).
- **Uniform things should look uniform.** Every run directory has the same
  layout. A method has the same colour and label in every plot. Every config
  has the same structure. Differences should carry meaning.
- **Make it pleasant, not merely possible.** Predictable behavior, no dead
  ends, and the shortest path through the common case. Ask what the tool
  feels like on the tenth use, not the first.

These are design decisions, so they are subject to the same rules as any
other. They build on what [research/](./research/index.md) has decided, and a
genuine conflict with a decided document is raised with the user rather than
resolved silently.

## Verify against intent, by running it

Every feature must be verified against what it is actually for, by
exercising it the way it will really be used. "It runs without errors" is
not verification; it is the absence of one failure mode. In ML, a training
run that does not crash proves about as much as a web page that renders.
Decide up front what success looks like (the intended behavior, plus the
reference it should match) and check the running system against *that*,
rather than accepting any plausible-looking result. Automated tests guard
against regressions; exercising the real system catches what they were
never written to look for.

- **Look at the data, not only the metrics.** Decode a batch of frames and
  actions and look at them. Replay a recorded trajectory. Watch rollout
  videos of the agent rather than trusting a reward curve. Misaligned
  actions, wrong colour channels, and an agent winning by an exploit are
  all invisible in a scalar.
- **Compare against the reference.** Before trusting the harness to judge a
  new method, reproduce a known result with it: a published baseline with
  a matching protocol, or a previous run of this project.
- **Use checks with known answers.** A model should be able to overfit a
  single batch. A random policy should score where random policies are
  known to score. A scripted or oracle policy should succeed where success
  is possible. A check that cannot fail is not a check.
- **Check across the conditions the claim covers:** several seeds, every
  task in scope, varied worlds, and both CPU and GPU paths if both are used.
  Behaviour is frequently condition-dependent and invisible in the one
  setting you happened to test.
- **Whatever the code leaves to a default, state explicitly.** Libraries
  disagree with their own earlier versions about what they leave unstated.
  For example, whether float32 matrix multiplies run in reduced-precision
  TF32 on GPU has changed between PyTorch releases, and simulators differ
  between versions. Pin versions and set behaviour explicitly rather than
  inheriting it, and treat a result from one version or one machine as
  evidence about that setup only.
- **Assert the numbers; do not read them off a picture.** "The curve looks
  higher" is not a result. Compute the difference and its spread across
  seeds. A probe that misses must fail rather than pass quietly.
- When verification surfaces a problem, fix it, re-verify, and add or extend
  an automated test that locks the fix in.
- If the project grows a browser-based surface (e.g. a results dashboard),
  exercise it in a real browser: in both light and dark themes, at narrow,
  mid, and wide widths, and in more than one engine wherever the code
  relies on unstated defaults.

## Fix recurring mistakes at the level of the principle

When a mistake — especially a repeated one — reveals a gap in this guidance,
close the gap with the general principle behind it, not a rule naming the
specific instance. A guideline that enumerates "remember to do X for feature
Y" ages badly and misses the next variation; the durable fix names the
underlying reason the mistake was possible, so it also covers cases nobody has
hit yet.

## When spawning subagents, be economical

Ensure that for any subagent that is spawned, choose the model used so that the
cost of that model is balanced against the quality and reliability of output
generated by that model. In general, delicate areas which require careful
thought necessitate more expensive models. Also, higher level decisions should
be made by more expensive models as well. Decisions that have a large downstream
impact need to be made carefully. Otherwise, suboptimal large decisions result
in lots of downstream churn which would be inefficient. Thus, the top-level
orchestrator model is likely an expensive model.
