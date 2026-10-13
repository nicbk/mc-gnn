# Feature Cache: Reuse Across Code Fixes and Clip Selections

**Kind:** feature (pipeline infrastructure).

**Problem:** cached encoder features (about 4.5 GB and about $0.95 per
encoder for the gate's 5,683 clips) are recomputed more often than they need
to be:
1. **Any edit to `extract.py` re-keys every feature,** even one that cannot
   change the output. The first such edit is the deferred thread-leak fix:
   FFmpeg decoding pinned to one thread per clip.
2. **Any change to the clip selection re-keys every clip,** because a single
   prepare key covers the whole selection. A larger or longer selection
   after the gate would re-extract clips that are already cached.

**Scope:**
- **Thread-leak fix.** Decode with `thread_type = "NONE"` and
  `thread_count = 1`, in a process pool rather than threads (avoids the
  heartbeat-starving GIL holds). See
  [../feasibility-gate/status.md](../feasibility-gate/status.md).
- **Proven-identical aliases.** When the extract code changes, re-extract a
  sample of clips with the new code. Only if every sampled feature and label
  is bitwise identical to the cached one, write an alias record under the
  new key that points at the existing files. Any difference means no alias;
  the recomputation cost is stated before it is paid.
- **Per-clip feature cache.** Key each clip's features by (clip id, dataset
  revision, encoder spec, extract code), not by the whole prepare key, so
  that a new selection extracts only the clips it adds.

- **Raw clips in shards (Volume I/O rule).** `extract`, a GPU stage, reads 2
  small files per clip (11.4k files). Prepare packs the raw clips into
  shards, and extract reads the shards. See the Volume I/O section of
  [../../research/experiment-tracking/run-records-and-caching.md](../../research/experiment-tracking/run-records-and-caching.md).
- **Feature shards,** not one file per clip, for the per-clip cache's
  storage (the same rule).

**Not in scope:** changing what is extracted (encoder, pooling, frame rate).

**Order:** after the feasibility gate's online evaluation (`gate_online`
recomputes keys from the current code, so extract code must not change
before it runs). Approved by the user on 2026-10-11.
