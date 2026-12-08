# Experiment log

Internal record of training/eval runs for the 42-dialect Formosan Whisper model, kept
because the actual artifacts (`outputs/`, `predictions_dir/`) are gitignored (too large)
and will eventually get cleaned up locally. Commands are exactly what `train_all.sh` /
`evaluate/evaluate_on_formosan_dialects.py` were invoked with at the time (see git history
of those files for the literal flags); this file records *what differed between runs and
why*, plus the headline numbers, so that context isn't lost once the local checkpoints are
gone.

## 2026-09-06 -> 2026-09-07: from-scratch fine-tune (abandoned)

`outputs/1e-5_all_formosan_dialects`

- Base model: `openai/whisper-large-v2`
- `--learning_rate 1e-5 --train_batchsize 2 --eval_batchsize 8 --gradient_accumulation_steps 64 --num_epochs 4`
- Train sets: `ntu_formosan_corpus` + `ilrdf_dicts` + `klokah` + `ithuan_formosan` (all 42
  dialects, per-dialect `<|lang_code|>` tokens added); eval on `klokah` + `ithuan_formosan`.
- Ran 3 of the planned 4 epochs (checkpoints 1159/2318/3477); best (by Trainer's own
  `eval_wer`) was the final one at epoch 3: **eval_wer=30.76%** (this is Trainer's
  built-in metric computed during training, not the per-dialect normalized WER/CER from
  `evaluate_on_formosan_dialects.py` below - the two are not directly comparable).
- Never pushed to the Hub and never put through the per-dialect eval sweep - superseded
  by the run below before that step happened, once it was clear that eval_wer was far
  worse than a continued-FT run from the same base data.

## 2026-09-08: continued fine-tune from `ILRDF/whisper-large-v2-formosan-all` (shipped model)

`outputs/ilrdf_init_1e-4_all_formosan_dialects`

- Base model: `ILRDF/whisper-large-v2-formosan-all` (our own prior baseline, already
  adapted to the 42 dialects but conditioned on a single placeholder language id rather
  than per-dialect tokens) instead of vanilla `openai/whisper-large-v2`.
- `--learning_rate 1e-4 --train_batchsize 2 --eval_batchsize 16 --gradient_accumulation_steps 64 --num_epochs 1`
  - Same train/eval dataset mix as the run above. Higher LR and only 1 epoch, on the
    theory that starting from a model that's already Formosan-adapted needs much less
    additional training than starting from the generic Whisper checkpoint.
- Single checkpoint (1159 = end of epoch 1). Trainer's own `eval_wer`: **9.83%** - a huge
  jump over the from-scratch run's 30.76% for ~3x less training.
- **This is the model that shipped.** Verified by reproducing the per-dialect eval sweep
  locally and matching the published model card / `asr_technical_report.docx` numbers
  exactly (e.g. klokah/ami-x-frng: wer=6.09, cer=1.84, norm_wer=4.63, norm_cer=1.6, to the
  decimal) -> pushed to the Hub as `ILRDF/whisper-large-v2-formosan-lang-tokens`
  (revision `2ce9be5a0`, 2026-09-08).
- Full per-dialect sweep (all 42 `klokah` dialects + 3 `ithuan_formosan` dialects,
  24,581 eval sentences, clean audio): **norm_wer=7.03%, norm_cer=2.09%** aggregated
  across every dialect (per-dialect breakdown is in the model card's `model-index` and in
  `ILRDF/whisper_formosan_asr_testset_results`).
- **Takeaway: warm-starting from our own dialect-adapted baseline instead of vanilla
  Whisper, at a higher LR, got a much better model in a fraction of the training time.**
  Worth defaulting to this recipe (continued-FT from the latest shipped checkpoint, not
  from-scratch) for the next round of training.

## 2026-09-08 -> 2026-09-09: noise-robustness SNR sweep

Additive MUSAN noise (`bilguun/musan-noise`, via `--snr_db`/`--noise_dataset` in
`evaluate_on_formosan_dialects.py`) mixed into the same 24,581-sentence eval set at fixed
SNRs, comparing the un-finetuned baseline against the shipped checkpoint above. All
numbers are normalized WER/CER (`whisper_norm`) aggregated over every dialect/dataset.

| model | conditioning | clean | SNR 10dB | SNR 15dB |
|---|---|---|---|---|
| `ILRDF/whisper-large-v2-formosan-all` (baseline, no dialect tokens) | `iso_placeholder` | wer=9.58 / cer=2.71 | wer=17.27 / cer=5.12 | *(not run)* |
| `ilrdf_init_1e-4` checkpoint-1159 (shipped, dialect tokens) | `dialect_token` | wer=7.03 / cer=2.09 | wer=14.28 / cer=4.32 | wer=11.00 / cer=3.15 |

- The shipped (continued-FT, dialect-token) model is both more accurate on clean audio and
  modestly more noise-robust in absolute terms than the un-finetuned baseline at the same
  SNR, though both degrade by a roughly similar relative amount at 10dB.
- Gap: the baseline was never run at 15dB, so there's no apples-to-apples baseline-vs-
  shipped comparison at that SNR - worth filling in if a complete noise-robustness story is
  needed later (e.g. for a report).
- Seed for noise selection/placement is fixed (`--seed`, default 0) per dialect config, so
  these specific numbers are reproducible by rerunning the same command.

## Open items / things not yet done

- Run A's final checkpoint was never put through the per-dialect sweep (no raw per-sample
  predictions on record) - if ever needed for a clean scratch-vs-warm-start writeup, it
  would have to be regenerated from `outputs/1e-5_all_formosan_dialects/checkpoint-3477`
  before that directory is cleaned up.
- Baseline model's SNR=15dB condition was never run (see table above).
- None of the noise-robustness sweep has been written into `asr_technical_report.docx` or
  any other delivered report yet - it currently only exists as raw predictions in
  `predictions_dir/` plus this log.
