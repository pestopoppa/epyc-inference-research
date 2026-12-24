# P3 Bulk-Campaign Entry Disposition (2026-12-24)

Campaign row `views/epyc-root-main/handoffs/active/eval-tower-program.md:272`. YAML and operator-gate citations resolve under `views/epyc-root-main/coordination/inference-batch/`.

**3 RUNNABLE · 7 BLOCKED_PRECONDITION · 0 RETIRED · 0 MISSING**

| ID | Entry | Disposition | Finding |
|---|---|---|---|
| DS-E1 | `entries/30-bulk-campaign.yaml:18` | BLOCKED_PRECONDITION | The throughput smoke cannot measure KV bytes per slot across the -np sweep. The KV harness remains build-gated (30-bulk-campaign.yaml:50-61, op-bundle.md:22,105-106). |
| A7 | `entries/30-bulk-campaign.yaml:364` | BLOCKED_PRECONDITION | The hard dependency BULK-DS-E1-kv remains blocked (30-bulk-campaign.yaml:398-399). ESC-3 resolved the per-cell invocation and an external -np loop is still required (30-bulk-campaign.yaml:404-407, op-bundle.md:106). |
| XMAS | `entries/30-bulk-campaign.yaml:464` | BLOCKED_PRECONDITION | The report script named in the declared cwd is absent (30-bulk-campaign.yaml:497-499). The successor accepts both flags (epyc-orchestrator/scripts/autopilot/model_gate_report.py:2789-2793). The default xmas_live_ab directory exists (model_gate_report.py:75), but an enforce-window root remains undesignated (op-bundle.md:60, 30-bulk-campaign.yaml:490-491). |
| hermes | `entries/30-bulk-campaign.yaml:848` | RUNNABLE | Launcher exists at its declared cwd (30-bulk-campaign.yaml:888-890). Requires a quiet window and single-slot frontdoor at context length 32768, plus the listed flag, topology and autopilot checks (30-bulk-campaign.yaml:866-883). |
| kbrag | `entries/30-bulk-campaign.yaml:945` | RUNNABLE | Launcher exists at its declared cwd (30-bulk-campaign.yaml:978-981). Requires a resident or refreshed KB-RAG index, active-safe host and stopped autopilot (30-bulk-campaign.yaml:960-973). |
| langgraph | `entries/30-bulk-campaign.yaml:1044` | RUNNABLE | Launcher and fixed task set exist at their declared cwd (30-bulk-campaign.yaml:1083-1086). Requires live frontdoor and architect_general in a quiet window with generalized interrupts disabled and the listed topology and autopilot checks (30-bulk-campaign.yaml:1058-1078). |
| ODLB-W3-01 | `entries/30-bulk-campaign.yaml:551` | BLOCKED_PRECONDITION | The lightonocr CLI engine has only a manifest stub (30-bulk-campaign.yaml:589-592, scripts/benchmark/odl_bench/manifest_stubs.py:38-59, backends.py:309-319). The HTTP OCR path (epyc-orchestrator/src/services/pdf_router.py:864) conflicts with the one-shot constraint. The rerun lacks a concrete parser-quality hypothesis or compatible HTML/table path, plus GT-mapped source PDFs (eval-tower-program.md:272, 30-bulk-campaign.yaml:560-564,582-583, op-bundle.md:30). |
| ODLB-W3-02 | `entries/30-bulk-campaign.yaml:650` | BLOCKED_PRECONDITION | The CLI names opendataloader_hybrid, absent from its backend resolver (30-bulk-campaign.yaml:688-692, scripts/benchmark/odl_bench/adapter.py:102, backends.py:309-319). The orchestrator backend exists (epyc-orchestrator/src/services/pdf_router.py:565). The table-heavy PDF/GT corpus needs designation and the :5002 health gate needs live confirmation (30-bulk-campaign.yaml:659-670,681-682,726-728, op-bundle.md:30). |
| ODLB-W3-03 | `entries/30-bulk-campaign.yaml:749` | BLOCKED_PRECONDITION | The command is a comment. Corpus designation, VL approval and the PDFRouter adapter gate remain (30-bulk-campaign.yaml:780-791, op-bundle.md:28-30,75). The standalone run-model route supports paddleocr_vl_1_6 (scripts/benchmark/odl_bench/adapter.py:425-429, paddleocr_vl.py:28) and GGUF/mmproj are present. The named PDFRouter adapter was absent from the inspected checkout. |
| K-ROPE | `entries/30-bulk-campaign.yaml:118` | BLOCKED_PRECONDITION | Worker Gemma4 MTP needs re-attestation (30-bulk-campaign.yaml:125-130,152-154, op-bundle.md:29). The command is a comment describing a missing long-context accuracy harness (30-bulk-campaign.yaml:160-161, op-bundle.md:22). |

RUNNABLE denotes an existing command path, conditional on dispatch-time checks. Live host, flag, kernel-era, topology and service attestations were outside this audit. Confirm applicability of the manifest’s production-consolidated-v9 pin (30-bulk-campaign.yaml:868,962,1060).

All ten task IDs occur exactly once across the entry YAML files. No retirement marker was found for them at the source row or in their entries.

The 200 PDF/GT pairs provisioned for document_extraction leave the Wave-3 structural corpus gate open (op-bundle.md:30).
