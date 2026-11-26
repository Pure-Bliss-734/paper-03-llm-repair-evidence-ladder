# What Does a Repair Statistic Measure?

**Private research package.** Distribution of these recorded model messages and scoring inputs is limited to the authors and authorized collaborators of the [numbered GitHub repository](https://github.com/Pure-Bliss-734/paper-03-llm-repair-evidence-ladder). Public distribution has not been approved.

Offline data and analysis for the [manuscript](https://doi.org/10.5281/zenodo.22668842) by Jiangwei Xue, Zhida Qin and Yuda Bi.

| Manuscript surface | Evidence and calculation |
|---|---|
| Tables 1–2, 9–11 | Construct definitions, claim card and operational variables in the manuscript source |
| Tables 3–5, 7, 13–14 | Row-level raw fields, 12 GLM contradictions, harmonized actions, fixed cells, support and task concentration |
| Tables 6 and 12 | All eight retained opportunities per cell, ordered-prefix and subset-averaged estimates |
| Table 8 | All 33 control attempts, including 12 infrastructure failures before verifier entry and 21 verifier-reached runs |
| Tables 15–16 and Appendix D | Prompt and result hashes, request/response coverage, UTC windows and dated evidence classes |
| Sections 4 and 7 | Frozen conditions, candidate order, exclusions, gold controls, 60 image identities, prompt-visibility findings, experiment runners and contract tests |

## Verify the downloaded archive

From the extracted package root, check the ZIP structure and contents and replay the recorded response scoring in a fresh temporary extraction.

<!-- RELEASE_COMMAND:verify -->
```sh
python3 tools/verify_release.py --archive <ARCHIVE_PATH>
```
<!-- END_RELEASE_COMMAND:verify -->

## Verify the scientific directory

Run the following command from the unmodified directory. It verifies the complete study file list and content identities, then replays the execution analysis and the model-response scorers without network access.

```sh
python3 -B analysis/verify_static_package.py --root .
```

For table generation install Python 3.11 and the pinned dependencies. To compile the manuscript install a LaTeX distribution with pdflatex, newtx, natbib, cleveref and the packages imported by paper/main.tex.

```sh
python3.11 -m venv ../repair-env
../repair-env/bin/python -m pip install -r requirements.txt
../repair-env/bin/python -B check_evidence.py
../repair-env/bin/python -B reproduce.py
../repair-env/bin/python -B experiment_code/tests/test_answer_state_contract.py

```

The evidence check recomputes the raw-to-harmonized rule, all within-cell discovery curves, same-execution contingency counts, request/response digest coverage and the timestamp ranges. The manuscript source can be compiled in a working copy of paper/ using compile.sh with PYTHON set to the installed interpreter. The table generation check regenerates the numerical macros and tables used by the manuscript. The two DeepSeek strata have disjoint task IDs. The GLM boundary stratum reuses the clean task IDs.

## Recorded responses and scoring

The experiment has 1,200 single-shot and 1,200 staged executions. The stored inference calls yielded 1,200 first-stage planning replies, 2,008 first edit-attempt replies and 584 second edit-attempt replies. Those 3,792 returned messages have 3,724 distinct UTF-8 texts. The 2,005 selected final replies refer back to edit attempts. An additional 31 edit attempts have a provider-error receipt without a response body. In 364 executions the first-stage plan failed and the final call was not issued. Requests with transport-level retries that did not yield a distinct stored model message are not counted as additional replies.

Each line of `evidence/responses/occurrences.jsonl` identifies the execution and stage or attempt. Use its `body_sha256` to look up the original message text in `content-<first hex digit>.jsonl` in that directory. A null digest has an explicit outcome. Returned message text was compared with the corresponding provider choice and its UTF-8 bytes. Historical provider transport envelopes and protected verifier material remain outside the package.

Run the following from the extracted package using Python and Git on PATH:

```sh
python3 score_responses.py
```

This command reconstructs the input files read by the historical parsers, calls those parsers on the recorded responses, repeats patch-policy and Git applicability checks, and recomputes state governance using the recorded applicability receipts. `evidence/scorer_inputs/tasks.json` supplies the editable directory names and task-relative file map. Compact source inputs carry the notices indexed in `third_party/task_materials.json`. The raw replies are byte-bound to their content hashes. Two upstream documentation examples use portable paths in the scoring inputs. Scorer results were checked against the full frozen task sources and the distributed inputs.

The extension planning parser used a literal forbidden-term predicate. The clean and GLM strata used a pattern-based predicate. Both are included. Across the GLM stratum, Git accepts patches on the frozen source for 47 edit attempts where historical patch checks recorded a failure. Of the selected final replies, 30 refer to such attempts. The two counts overlap. `evidence/scorer_inputs/source_check_differences.json` identifies each discrepancy. Fresh patch applicability and the recorded criterion are separate outputs. The saved per-attempt Git check and the canonical endpoint can also differ for the same selected reply. The archived local receipt is positive on 145 selected replies where the canonical row has a negative patch-check flag, and on one where that flag is missing. This includes the twelve GLM raw-action contradictions. The local check and a subsequent protocol-level decision can answer different questions. Table generation retains the published historical measurement definitions. The raw responses also support direct replay of the stage-two plan/edit contract for all 836 selected episodes for which such a diagnostic was archived.

To compare using a separately obtained full source collection, supply its root to `score_responses.py --task-data PATH`. It should contain the directories `roadmapbench_30_clean` and `roadmapbench_random30_extension_seeded_20260710`, with the indicated task IDs and their `environment/repo` trees. The benchmark source is [RoadmapBench](https://huggingface.co/datasets/UnipatAI/RoadmapBench). Instruction and task-spec identities are in `third_party/task_materials.json`. Run `python3 -B check_harness.py --task-data PATH` on the same task collection to check generated initial, staged and repair prompts against the archived prompt files. The DeepSeek single-shot arm uses the base template; the GLM single-shot arm uses the profiled template. The extension stratum uses literal matching in its planning predicate. The tier runner exposes these historical choices through `--single-shot-template`, `--stage2-template` and `--planning-rule`; its `--dry-run` option constructs a plan without hosted inference.
The project harness, stage parser, prompt builders, strict edit transport, governance predicate and Docker verifier invocation are in `experiment_code/scripts/`. The inputs in this package support offline response scoring, contract tests and table generation. Historical verifier outcomes are archived observations; repeating their container execution requires the separately acquired task images and protected verifier.

## Row correspondence

Each line of evidence/executions.jsonl records the scientific fields from the execution selected by the canonical result timestamp, its frozen plan-row digest, available artifact digests, and a checksum for the distributed row. A missing artifact hash denotes unavailable historical evidence. The 2,400 rows contain 2,400 prompt hashes, 2,036 request-metadata hashes and 2,005 raw-response hashes. Private provider payloads, model weights, Docker layers and protected verifier files are outside the distribution. A digest for an omitted file permits comparison by a holder of that file.

The historical replay index and row ledger each have their own self-hashes. In 480 clean DeepSeek rows and 480 extension DeepSeek rows, the ledger digest named in the historical replay index belongs to the other model. The corresponding model, task, arm, row index, timestamp and available raw-response hashes identify the aligned row. The distributed records retain both ledger references under historically_referenced_ledger_sha256 and historical_ledger_sha256. The discrepancy concerns the index link. The canonically keyed outcome and opportunity calculations can be checked independently.

The image records preserve the historical platform, manifest and layer identities, default command and working directory. The prompt audit links each scanned prompt to its execution by row ID and retains the boundary-term counts, feedback-section indicator, findings and content hash. Historical serving conditions limit fresh model replication. The [license map](LICENSE.md) identifies the terms applying to each material class.
