# Evaluation protocols

The simulation implementation is cross-checked against Sections 3–4 and Appendices A–D of *TempoLAM: Stable Event Content and Adaptive Temporal Alignment for Long-Horizon Manipulation*, arXiv:2612.07906v1. The code includes simulation training, evaluation and analysis. The original selected checkpoints, benchmark episode plans, DEV/TEST annotations and measurement inputs are required to regenerate the exact paper results.

For RoboCasa, retain complete 20 Hz rows and assemble with `--observation-stride 2`. Prepare native batches from these selected observation indices. Do not delete alternating control rows or change the nominal interval to 0.05 seconds: the former corrupts action timing, and the latter prevents the 0.5x observation intervention from adding observations in this interface.

Inference accepts native fine-tuned weights via `tempolam_checkpoint` or `finetuned_checkpoint`. Fine-tuned TempoLAM also requires `instruction_embeddings`, a full-instruction-to-vector/NPY mapping or a JSON path to that mapping. NPY paths are relative to the mapping JSON. Use the same embeddings as training feature preparation.

Build RoboCasa plans with `--protocol robocasa-main` for 18 AS, 16 CS and 16 CU tasks at 50 episodes each, or `--protocol robocasa-tempo` for 16 CS tasks at 25 episodes each. Supply the original task identities and schedule inputs and share the frozen plan across methods. Invalid episodes prevent a complete aggregate. Speed conditions report ordinary task success for complete runs, alongside the command-coordinate sampling scope and physical-path verification status.

RoboDojo uses the official evaluator callback. `scripts/evaluate.py --robodojo-ledger <rows.jsonl> --plan <frozen.json> --output <folder>` aggregates official per-episode records. The records contain id, task, group, success and score in [0,1]. Generalize also requires scene equal to standard or randomized, with 25 episodes of each per task. Every task has 50 episodes.

Include the original per-episode seed in both the plan and the ledger. Where a planned seed is present, a missing or different ledger seed is rejected. Legacy plans without seeds remain readable but report `seeds_verified=false`; they do not establish the paper's seed protocol.

Retrieval and plotting offer `--paper-cohort` to validate the stated counts using the original annotated event files. Exported split files can feed the retrieval script directly. Plotting fits all TEST entries before displaying eight classes.

Profiling samples contain observations from episode start, executed_commands, prior_replan_timestamps and optionally decision_timestamp. Historical replans restore event memory before timing. The timed call processes new observations and generates the current chunk. Use the same samples and settings for both methods.
