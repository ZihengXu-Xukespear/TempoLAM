# Paper-to-code map
| Paper | Implementation | Entry point |
|---|---|---|
| ECE / event memory | models.py, runtime.py | core.encode_context / runtime.step |
| ATM / observed motion | models.py, runtime.py | observe / command_summary |
| Policy conditioning | xr1.py | XR1Bridge.prepare / velocity |
| Training objective | training.py | scripts/train.py |
| Table1 RoboCasa | benchmarks.py, policy.py | scripts/evaluate.py |
| Table 2 RoboDojo | `integrations/robodojo/`, `src/tempolam/metrics.py` | `scripts/evaluate_robodojo.py` and official result aggregation |
| Figure 3 qualitative comparison | RoboCasa evaluation | Select matching rollouts and extract frames from their source videos |
| Table 4 tempo robustness | tempo.py | scripts/build_eval_plan.py / evaluate.py |
| Table 5 event representation | baselines.py, metrics.py | export_event_embeddings.py / evaluate_retrieval.py |
| Figure 5 t-SNE | fixed full-set fit, selected display | scripts/plot_tsne.py |
| Table 6 component ablation | model.variant + separate train | configs/robocasa_ece_only.json, robocasa_atm_only.json |
| Table 7 parameter / inference efficiency | module count; full-pipeline callable | count_parameters.py / profile_inference.py |


Figure 3 is a qualitative visualization. The source rollout videos and the exact frame selection are separate experiment artifacts.
