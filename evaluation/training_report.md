# ClarityLM — historical training report

## Provenance

The project owner identifies ClarityLM as the renamed Jaydari GPT project. This report records the original Jaydari training run, recovered from the owner's `jaydari_gpt.zip` archive. The original and renamed notebooks use matching core training settings. The separately installed ClarityLM-RAG adapter has not been independently hash-compared.

Source: `jaydari_gpt/checkpoint-3500/trainer_state.json`. The epoch-1 checkpoint records step 1750 and epoch 1.0; the final state records step 3500, max_steps 3500 and epoch 2.0. The archive's final exported adapter and final checkpoint adapter have identical SHA-256 hashes:

`ccff7a4cb1c28dfa9482a09b9bcf3d55c61929d88994e1ef28c47c7d69eaa1f0`

The source trainer-state SHA-256 is recorded in [training_metrics.json](training_metrics.json). Weights, optimizer states and private archive contents are not published here. The parameter count was obtained by summing saved Safetensors tensor shapes, without executing serialized checkpoint objects.

## Training results

| Metric | Recorded or derived result |
| --- | ---: |
| Dataset subset (notebook configuration) | 7,000 examples |
| Completed epochs | 2 |
| Optimizer steps | 3,500 |
| Logging intervals | 175 |
| Final logged cumulative num_tokens | 2,683,790 |
| First logged loss (step 20) | 1.4868 |
| Last logged loss (step 3500) | 1.1513 |
| First-to-last relative loss reduction | 22.57% |
| Minimum logged loss (step 2160) | 1.0598 |
| First logged mean token accuracy | 61.86% |
| Last logged mean token accuracy | 69.47% |
| Saved adapter parameters | 1,126,400 |
| Adapter size | 2,264,400 bytes (2.16 MiB) |
| Adapter parameters / nominal 1.1B base size | approximately 0.10% |

![Training loss](training_loss.svg)

![Training token accuracy](token_accuracy.svg)

| Logged-interval mean | Epoch 1 (87 logs) | Epoch 2 (88 logs) |
| --- | ---: | ---: |
| Loss | 1.2010 | 1.1745 |
| Mean token accuracy | 69.47% | 70.11% |

[Training history](training_history.json) includes all 175 logged steps, loss and token accuracy (converted to percent and rounded to four decimal places); epoch is derived from step / 1750. The charts display these values and a trailing 10-log mean. Epoch averages are unweighted means of the recorded intervals, not token-weighted corpus metrics. First-to-last loss reduction is not a comparison against the original base model; step 20 is already part of fine-tuning. Logged training token accuracy is not answer correctness.

## Reproducibility

The original exported model card records PyTorch 2.9.0+cu126, Transformers 4.57.3, PEFT 0.18.0, TRL 0.27.0, Datasets 4.0.0 and Tokenizers 0.22.2. These are historical versions, not a tested dependency lockfile. The actual trainer state records logging every 20 steps, unlike the notebook's configured 30. The exact dataset revision, hardware used and complete runtime configuration remain unverified.

## Evaluation limitations

No held-out validation loss, independent test set, base-versus-fine-tuned benchmark, or RAG retrieval accuracy is established by the archive. No estimated scores are presented as measured results. A future evaluation can use the saved adapter without retraining; it should compare both models on the same held-out examples with consistent prompts and decoding settings. Retrieval evaluation is a separate experiment for the companion RAG application.

See [original notebook](https://github.com/ulugbek-lab/Jaydari.gpt/blob/main/jaydari_gpt.ipynb) and [ClarityLM-RAG](https://github.com/ulugbek-lab/ClarityLM-RAG).
