# Q8 activation pruning on Kaggle

The private job evaluates the Cartesian product of thresholds 1–100 per mille for layers 0–11 and 12–23. Each decision compares a 32-channel activation block's peak with the maximum over its 512-channel tile. The mask depends on each sequence and position. A threshold of 100 means a cutoff of 10% of the tile peak, not a target sparsity of 10%.

The standalone script checks the local GGUF SHA-256, unpacks Q8_0 weights for CUDA FP16 matrix multiplies and propagates the masks through the 24 text layers. It reuses intermediate states across configurations sharing the first threshold. It evaluates full-vocabulary next-token distributions on 8 synthetic prefixes plus 4 held out. It omits the MTP draft head. The CUDA implementation masks activations before dense multiplication. It measures numerical effects and the fraction of blocks eligible for skipping, not sparse kernel latency, generation TPS, conversation parity or compiled model size.

The shortlist requires all eight screening top tokens to match, minimum logit cosine >= 0.99, maximum KL divergence <= 0.02 nats and positive pruning. Ranking uses the screening split only. Check the holdout results separately. The local engine accepts a single global threshold, so only equal-threshold pairs currently map directly. Do not auto-promote any configuration without real Iris Xe tests.

## Reproduce and retrieve

- Run `python3 kaggle_pruning/prepare.py` in the original workspace to regenerate the tensor manifest from the local Q8 GGUF and cached tokenizer.
- Run `python3 kaggle_pruning/package.py` to assemble the standalone private kernel in `build/kaggle-job`. The source dataset is private and pinned to the checksum in the manifest. A push starts a new GPU version and consumes quota.
- Test the parallel recurrence with `python3 -B kaggle_pruning/test_sweep.py`.
- Inspect the current job and retrieve the results after completion with the authenticated Kaggle CLI.

```sh
kaggle kernels status mdhaarith/tfactory-q8-active-pruning-10000
kaggle kernels output mdhaarith/tfactory-q8-active-pruning-10000 -p build/kaggle-results
```

The job writes `screen.csv`, `progress.json` and `shortlist.json`. It makes no changes to the original GGUF or local RSI state.
