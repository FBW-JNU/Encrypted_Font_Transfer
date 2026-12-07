# Encrypted Font Transfer

Encrypted Font Transfer extends Handwriting Transformers with key-conditioned watermark embedding, extraction, robustness evaluation, and multi-user attribution experiments.

This public source package excludes datasets, user keys, experiment logs, and reported result files. It includes ten pretrained detectors for image-only multi-user attribution; see [pretrained_models/multi_user_attribution/README.md](pretrained_models/multi_user_attribution/README.md).

## Repository layout

```text
.
├── data/                         # Dataset loaders and preparation tools
├── demo.py                       # One-image generation and extraction example
├── evaluation/                   # Key, robustness, and new-attack evaluation
├── models/                       # Generator, extractor, OCR, and noise modules
├── multi_user_experiments/
│   └── multi_user_attribution_experiment/
├── pretrained_models/
│   └── multi_user_attribution/    # Ten ready-to-load detector weights
└── train.py                      # Main encrypted font-transfer training entry point
```

The included multi-user attribution experiment trains one joint open-set model over all registered users and rejects unknown inputs using a validation-calibrated presence threshold.

The current generator configuration uses an 8-layer Transformer decoder for new training. Historical main-model and multi-user generator checkpoints in the original project use a 3-layer decoder; they require their matching 3-layer architecture and cannot be treated as trained 8-layer weights. The separately released attribution-detector weights are not generator checkpoints.

See [evaluation/README.md](evaluation/README.md) for the three evaluation scripts and their configuration.

## Minimal demo

With a trained main-model checkpoint, its matching 512-bit registered key, the test-set pickle, and the word list available locally, run:

```bash
python demo.py --checkpoint saved_models/your-experiment/model.pth \
  --key saved_models/your-experiment/key.pt \
  --dataset files/IAM-32.pickle --english-words files/english_words.txt
```

The demo picks one reproducible test sample, generates `outputs/demo/generated.png`, extracts the checkpoint's 128-bit identity code from the saved image, and prints its BER. Use `--output`, `--seed`, and `--device` to change those defaults. The checkpoint, key, and dataset must belong to a compatible experiment; this source package does not include a main-model checkpoint or private registered key. Keep those assets and generated samples out of Git. This is a functional illustration, not a substitute for the full evaluation scripts. See [DEMO.md](DEMO.md) for complete usage and interpretation notes.

## Installation

Python 3.10 or newer is recommended. Create an isolated environment and run:

```bash
python -m pip install -r requirements.txt
```

See [INSTALL.md](INSTALL.md) for the expected local assets and directory structure.

## Main training

Place the IAM or CVL pickle and `english_words.txt` under `files/`, then review `params.py` and run:

```bash
python train.py
```

The generator and extractor Adam optimizers initialize at `2e-4` (`G_LR` and `Ext_LR`). This entry point steps only the extractor, on batch indices 0, 2, 4, ... within each epoch. It still stops after `EPOCHS` complete passes; the progress bar counts batches, not optimizer updates. The available main-training records do not identify which stage used the reported 20,000 iterations, so this command does not impose a 20,000-update budget. The separate attribution runs are not evidence for that budget.

Weights, keys, generated images, and logs are written only to ignored local directories. Weights & Biases is disabled by default. To enable it, authenticate outside the repository and set `WANDB_MODE=online`; never store an API key in source code.

## BER and decision thresholds

For a target bit vector `b` and a binarized extracted vector `b_hat`, both of length `L`, the bit error rate is:

```text
BER = number_of_mismatched_bits / L
```

Extractor probabilities are converted to bits at `0.5`. This bit-binarization threshold is different from the sample-level acceptance threshold: a sample is accepted only when its BER or calibrated presence score passes the rule selected on the validation split. Test data is never used to choose that rule.

## Multi-user experiments


```bash
cd multi_user_experiments/multi_user_attribution_experiment
cp config.example.json config.json
python main.py train --config config.json
```

Private user keys, registered templates, base checkpoints, and datasets must remain local. 

The pretrained detector package supports score-only attribution on existing images. It does not include generation, watermark embedding, or BER extraction weights. Its detector architecture differs from the compact training example above.


## License

See [LICENSE](LICENSE).
