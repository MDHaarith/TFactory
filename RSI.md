# TFactory experimental pruning controller

This is a bounded inference optimizer for Qwen3.5-0.8B Q8_0 on Iris Xe. It adjusts one execution parameter across runs. It does not train, rewrite its own code, change the GGUF file, raise power limits, or execute code returned by a provider. Standard `tfactory chat --conversation` uses the dense model. This checkout expects a build in `build/` and the model at `~/models/Qwen3.5-0.8B-Q8_0.gguf`.

## Run locally

```sh
tfactory rsi status
tfactory rsi tune --rounds 2
tfactory rsi chat
```

Use `tfactory rsi serve` for the loopback server. Only these RSI launches load the validated profile. Restart a session to use a newly accepted profile. Use `tfactory rsi rollback` to return to the previous accepted threshold or `tfactory rsi reset` for dense inference. Reset keeps trial history. The controller locks profile changes and replaces `build/rsi/state.json` atomically. A changed executable, private Vulkan or llama-common library, model or controller file invalidates the profile based on file metadata. History and the active profile are local to this build.

## Optional provider

Choose a supported text model ID from the provider. The CLI prompts privately for a key, or reads `DEEPSEEK_API_KEY` or `OPENCODE_GO_API_KEY` from the environment. Do not put keys in chat, command arguments, repository files or benchmark logs.

```sh
tfactory rsi tune --provider deepseek --api-model MODEL_ID --rounds 2
tfactory rsi tune --provider opencode-go --api-model MODEL_ID --rounds 2
```

Each remote round makes one potentially billable request. It sends the requested model ID, fixed tuning instructions, active threshold and the last 24 trial thresholds, outcomes and gains. It does not send chat inputs, outputs, hashes, source files or weights. The controller accepts only a JSON object like `{"threshold":25}`. Duplicate, out-of-range and malformed proposals fail closed. HTTP errors stop the run. The previous active setting remains intact.

See [DeepSeek Chat Completions](https://api-docs.deepseek.com/api/create-chat-completion), [OpenCode Go endpoints](https://opencode.ai/docs/console/go/), [OpenCode inference](https://opencode.ai/docs/console/api/inference/).

## What the shader skips

In the 3,584-wide FFN down projection, each SIMD16 subgroup scores 16 blocks of 32 channels. For each token column, the kernel compares each Q8_1 activation scale against the highest scale in the subgroup multiplied by the threshold divided by 1,000. At 50, the cutoff is 5% of that local maximum. This does **not** mean 5% of the network is removed. The mask changes with the activations. If a block is unused across all columns, the shader skips the corresponding weight loads for both output rows. Otherwise it skips only the inactive columns' dot products. The fused gate and up projections still run, as do attention and full target vocabulary scoring. The driver may still issue cache-line transactions for partially active subgroups.

Zero disables pruning. For a one-off experimental run independent of the saved profile, use `TF_XE_PRUNE_PERMILLE=25 tfactory chat --conversation`. This bypasses the controller's approval checks and can change output. Unset the variable for normal use.

## Acceptance rules

- Local search starts at 50 per mille. It narrows the cutoff after a quality rejection and explores larger cutoffs after a speed rejection. Remote proposals replace this heuristic. Runs are limited to 1–20 trials.
- A trial must match CPU top tokens with at least 0.99 logit cosine at three checkpoints. The controller also compares fixed-seed answers against the active profile on two separate two-turn conversations, capped at 96 tokens per reply. The second pair reverses the execution order. Any changed reply rejects the candidate. This is a conservative reproducibility check, not a general measure of intelligence.
- Each process starts at 68°C or below, using this laptop's Linux package sensor. Start temperatures must be within 5°C per pair and the observed start and end MMIO limits must agree. Thermal drift within a trial remains possible. Avoid other GPU workloads.
- Both pairs must improve their mean per-turn generation rates by at least 5%. A faster single reply cannot win on its own. No claim is made about untested prompts. Use independent prompts and repeated sessions before relying on an accepted profile.
