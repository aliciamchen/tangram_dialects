---
name: build-report
description: Use when compiling, checking, or updating a manuscript in writing/ (main.tex or the cover letter), syncing figures or statistics into it, or diagnosing a LaTeX build with undefined citations, an empty .bbl, or a truncated PDF.
allowed-tools: Bash, Read, Grep, Glob
---

# Build the manuscript

Work in `writing/manuscript/`, the article's Overleaf project. The author owns the framing, venue and prose. Apply agreed edits in the TeX source. Leave the preregistration frozen.

1. **Sync the inputs.** Run `make sync` from the repository root. It copies the generated TeX macros and the author's Illustrator exports into the article. To trace a statistic, look up its macro in `results/macros/index.csv`. Correct the source and regenerate the macro when needed.

2. **Compile and check the log.** From the manuscript directory, run `latexmk -pdf -halt-on-error -file-line-error main.tex`. Require a successful exit. Check the final log for missing commands, citations and references, and read any bibliography warnings. A match for `Undefined control sequence` identifies a broken command even if a PDF exists. Compare the page count with the previous build. Report unresolved warnings.

   ```bash
   rg -ni 'undefined control sequence|undefined (references|citations)|(reference|citation).*undefined' main.log
   rg -ni 'warn(ing)?|error' main.blg
   ```

3. **Recover from a Dropbox race.** If all citations are undefined, the bibliography is empty, auxiliary files contain NUL bytes or the PDF is truncated, copy the project outside Dropbox. Clean that copy with `latexmk -C`, locate and clear the current user's stale biber PAR cache, then rebuild and check the scratch copy. Copy back only the verified PDF.
