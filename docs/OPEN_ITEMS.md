# External inputs and validation

- Benchmark-specific native checkpoint/processor, dataset paths and trajectory split manifests.
- Frozen evaluation task/initial-state manifests, independent DEV/TEST event labels and historical result ledgers.
- Complete-dataset training and native simulator rollouts. Small-fixture real XR-1 checkpoint parity and conditioning gradients passed on RTX 5090.
- Native controller and physical trajectory validation. The clarified protocol uses finite-rate samples of a command-coordinate reference; interpolated command endpoints do not establish identical physical motion.
- RTX 5090 timing and memory measurements using recorded complete causal decision histories.
