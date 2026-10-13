# Acceptance: Feature Cache

Written before implementation.

**Outcomes:**
1. **The leak is gone.** Extraction of the gate's selection runs with a flat
   thread count (sampled in the container), with no out-of-memory kill and no
   Modal heartbeat timeout.
2. **Aliases only for identical output.**
   - A sample of at least 50 clips per encoder, re-extracted with the new
     code, matches the cached `.npz` contents bitwise (features, buttons,
     camera, gui_open, event_key) before the alias is written.
   - A test shows a deliberately changed extractor produces no alias.
3. **The gate's features are reused.**
   - After the fix, requesting the gate's V-JEPA 2 and DINOv3 features
     returns the existing files, extracting only the sample.
   - The run record says it is an alias, and of which key.
4. **A new selection extracts only new clips.** Growing the selection (for
   example `n_family_extra` 3000 to 3500) extracts only the added clips,
   checked by counting the clips extracted in that run. Cost is stated
   before any paid run.
5. **No silent staleness.** Changing the encoder spec, the dataset revision
   or the extract code (other than through a proven alias) still changes the
   per-clip key. Unit tests show each case.

**Budget:** sample re-extraction about $0.05 per encoder; no full
re-extraction.
