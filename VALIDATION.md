# Release validation

Date: 2026-12-29. This is a local candidate; publication status is tracked outside this repository.

- Frozen aggregate integrity check: passed for five encoders, nine aggregators, three seeds, 2,000 resamples, 2,216 examinations and 1,843 patients. It verifies existing summaries, not newly estimated scientific results.
- Graphical abstract script: executed successfully using Python 3.11.15, NumPy 2.4.3 and Matplotlib 3.10.9; output 2550 × 915 pixels. Scientific values and layout are unchanged from the manuscript script; only input/output locations were adapted.
- The default local Python lacked Matplotlib; the existing project plotting environment was used. Install the listed aggregate dependencies in a suitable environment.
- All 65 Python source files parsed successfully. Static scans found no recognized credential literals, private keys, author-local home paths or dataset patient identifier literals in the publication file set.
- No patient data, trained models, prediction arrays, binary feature caches, training logs or restricted research archive are included.
- No training, feature extraction, inference, or patient-bootstrap run was performed for this release. Source import parsing does not guarantee all optional runtime dependencies are available. The historical reference workflows need local paths and supporting data configured and were not executed.
- The source engine's static import dependency closure is included; third-party model checkouts, packages and model/data licenses must be obtained separately. No blanket license has been inferred.

Static scanning has a limited pattern vocabulary and is not a mathematical guarantee of absence of sensitive information. The explicit allowlist of copied source/configuration/aggregate files is the primary release boundary.
