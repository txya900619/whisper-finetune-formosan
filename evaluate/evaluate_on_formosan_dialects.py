import argparse
import csv
import json
import os
from pathlib import Path

import jiwer
import numpy as np
import torch
from datasets import Audio, get_dataset_config_names, get_dataset_split_names, load_dataset
from jiwer.alignment import _construct_comparison_string

import evaluate
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from whisper_finetune_formosan.text_normalizer import normalize_formosan_text as whisper_norm

wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")


def load_noise_pool(noise_dataset, sampling_rate=16000):
    """Load every clip of a raw noise dataset (e.g. bilguun/musan-noise) as plain float32
    numpy arrays, once, for repeated additive mixing at arbitrary SNRs."""
    split = get_dataset_split_names(noise_dataset)[0]
    ds = load_dataset(noise_dataset, split=split)
    ds = ds.cast_column("audio", Audio(sampling_rate=sampling_rate))
    return [np.asarray(row["audio"]["array"], dtype=np.float32) for row in ds]


def mix_noise_at_snr(speech, noise_pool, snr_db, rng):
    """Additively mix a random noise clip from noise_pool into `speech` at the given SNR
    (dB), using each signal's mean-square power - looping the noise if it's shorter than
    the speech, or taking a random contiguous slice if it's longer."""
    speech = np.asarray(speech, dtype=np.float32)
    noise = noise_pool[rng.integers(0, len(noise_pool))]
    n = len(speech)
    if len(noise) >= n:
        start = rng.integers(0, len(noise) - n + 1)
        noise_seg = noise[start : start + n]
    else:
        noise_seg = np.tile(noise, n // len(noise) + 1)[:n]

    speech_power = np.mean(speech.astype(np.float64) ** 2) + 1e-12
    noise_power = np.mean(noise_seg.astype(np.float64) ** 2) + 1e-12
    target_noise_power = speech_power / (10 ** (snr_db / 10))
    scale = np.sqrt(target_noise_power / noise_power)
    mixed = speech + (noise_seg * scale).astype(np.float32)
    return np.clip(mixed, -1.0, 1.0)


def visualize_alignment_with_ids(output, ids, show_measures=True, skip_correct=True):
    """Same as jiwer.visualize_alignment(), except each sentence is headed by its own
    dataset row id instead of a bare running index - lets an error in the dump be traced
    straight back to the specific audio file instead of just "sentence 7"."""
    references = output.references
    hypothesis = output.hypotheses
    alignment = output.alignments
    is_cer = isinstance(output, jiwer.process.CharacterOutput)

    final_str = ""
    for row_id, gt, hp, chunks in zip(ids, references, hypothesis, alignment):
        if skip_correct and (len(chunks) == 0 or (len(chunks) == 1 and chunks[0].type == "equal")):
            continue
        final_str += f"=== {row_id} ===\n\n"
        final_str += _construct_comparison_string(gt, hp, chunks, include_space_seperator=not is_cer)
        final_str += "\n"

    if show_measures:
        final_str += "=== SUMMARY ===\n"
        final_str += f"number of sentences: {len(alignment)}\n"
        final_str += (
            f"substitutions={output.substitutions} deletions={output.deletions} "
            f"insertions={output.insertions} hits={output.hits}\n"
        )
        if is_cer:
            final_str += f"\ncer={output.cer * 100:.2f}%\n"
        else:
            final_str += (
                f"\nmer={output.mer * 100:.2f}%\nwil={output.wil * 100:.2f}%"
                f"\nwip={output.wip * 100:.2f}%\nwer={output.wer * 100:.2f}%\n"
            )
    else:
        final_str = final_str[:-1]

    return final_str


def get_text(sample):
    if "text" in sample:
        return sample["text"]
    elif "sentence" in sample:
        return sample["sentence"]
    else:
        raise ValueError(
            "Expected transcript column of either 'text' or 'sentence'. Got sample of "
            f"{list(sample.keys())}. Ensure a text column name is present in the dataset."
        )


def get_text_column_names(column_names):
    if "text" in column_names:
        return "text"
    elif "sentence" in column_names:
        return "sentence"


def load_model_and_processor(args):
    if args.is_public_repo:
        model_id = processor_id = args.hf_model
    else:
        # A checkpoint-N/ subdirectory saved by Seq2SeqTrainer only has the model
        # weights/config - the tokenizer/processor files (tokenizer.json etc, saved
        # once via processor.save_pretrained(training_args.output_dir), not per
        # checkpoint) live one level up. Loading each from_pretrained() straight from
        # its own directory needs no file copying - both loaders only read what they
        # need, so there's no requirement that model and tokenizer files be co-located.
        model_id = args.ckpt_dir
        processor_id = args.processor_dir or str(Path(args.ckpt_dir).parent)

    processor = WhisperProcessor.from_pretrained(
        processor_id, language=args.language, task="transcribe"
    )
    model = WhisperForConditionalGeneration.from_pretrained(
        model_id,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
    ).to("cuda")
    model.eval()

    # Defensive clear for both the saved config and the (possibly separately-loaded)
    # generation_config - some checkpoints (including third-party ones like the
    # ILRDF/whisper-large-v2-formosan-all baseline) carry a stale forced_decoder_ids
    # from whatever recipe originally trained them. Passing our own forced tokens
    # below on top of a nonzero one is at best a deprecation warning and at worst a
    # silent conflict, so always start from a clean slate.
    model.config.forced_decoder_ids = None
    if hasattr(model, "generation_config"):
        model.generation_config.forced_decoder_ids = None

    return model, processor


def resolve_dialect_prefix(processor, model, dialect):
    """Build the 4-token forced generation prefix for a Formosan dialect fine-tuned
    with train/fine-tune_on_formosan_dialects.py's added <|{lang_code}|> tokens.

    Passing decoder_input_ids to Whisper's generate() is taken completely verbatim
    (transformers/models/whisper/generation_whisper.py's _prepare_decoder_input_ids
    returns it as-is when present in kwargs) - unlike the base GenerationMixin it does
    NOT auto-prepend decoder_start_token_id. Training's decoder_input_ids (built by
    shift_tokens_right from labels) always starts with it, so this must be built
    explicitly here rather than relying on the deprecated forced_decoder_ids kwarg or
    an auto-prepend that doesn't happen. Omitting it produces degenerate repeated
    output, verified directly against a fresh whisper-large-v2 - see the fix in
    train/fine-tune_on_formosan_dialects.py's DataCollatorSpeechSeq2SeqWithPadding.
    """
    lang_token = f"<|{dialect}|>"
    lang_token_id = processor.tokenizer.convert_tokens_to_ids(lang_token)
    if lang_token_id == processor.tokenizer.unk_token_id:
        raise ValueError(
            f"'{lang_token}' is not a token in this checkpoint's tokenizer. Make sure "
            "--hf_model/--ckpt_dir points at a checkpoint fine-tuned with "
            "train/fine-tune_on_formosan_dialects.py (which adds one such token per "
            "dialect), and that this dialect is one it was trained on. Use "
            "--conditioning iso_placeholder to evaluate a baseline model that has no "
            "such per-dialect tokens (e.g. ILRDF/whisper-large-v2-formosan-all)."
        )
    decoder_start_token_id, _, transcribe_token_id, notimestamps_token_id = (
        processor.tokenizer.prefix_tokens
    )
    assert decoder_start_token_id == model.config.decoder_start_token_id
    return [decoder_start_token_id, lang_token_id, transcribe_token_id, notimestamps_token_id]


def model_tag(args):
    tag = args.hf_model if args.is_public_repo else args.ckpt_dir.rstrip("/").split("/")[-1]
    if args.snr_db is not None:
        tag += f"_snr{args.snr_db:g}dB"
    return tag


def evaluate_config(args, model, processor, dataset_name, config_name, noise_pool=None):
    try:
        split_names = get_dataset_split_names(dataset_name, config_name)
    except Exception as e:
        print(f"SKIP {dataset_name}/{config_name}: could not list splits ({e})")
        return None
    if args.split not in split_names:
        print(f"SKIP {dataset_name}/{config_name}: no '{args.split}' split")
        return None

    dataset = load_dataset(dataset_name, config_name, split=args.split)
    dataset = dataset.filter(lambda x: x["audio"] is not None)
    if len(dataset) == 0:
        print(f"SKIP {dataset_name}/{config_name}: no usable rows")
        return None
    if "duration" in dataset.column_names:
        dataset = dataset.filter(lambda x: x["duration"] < 30.0)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

    dialect = dataset["lang_code"][0] if "lang_code" in dataset.column_names else config_name
    text_column_name = get_text_column_names(dataset.column_names)

    if args.conditioning == "dialect_token":
        prefix = resolve_dialect_prefix(processor, model, dialect)
    else:
        prefix = None  # iso_placeholder mode uses generate(language=, task=) instead

    ids, predictions, references, norm_predictions, norm_references = [], [], [], [], []
    # Seeding once per config (not once per script run) keeps noise selection/placement
    # reproducible per dialect regardless of how many other configs ran before it.
    rng = np.random.default_rng(args.seed) if noise_pool is not None else None

    def map_to_pred(batch):
        audios = batch["audio"]
        arrays = [audio["array"] for audio in audios]
        if noise_pool is not None:
            arrays = [mix_noise_at_snr(a, noise_pool, args.snr_db, rng) for a in arrays]
        input_features = processor.feature_extractor(
            arrays,
            sampling_rate=audios[0]["sampling_rate"],
            return_tensors="pt",
        ).input_features.to("cuda", dtype=model.dtype)

        ids.extend(batch["id"] if "id" in batch else [None] * len(audios))
        references.extend(batch[text_column_name])
        norm_references.extend([whisper_norm(t) for t in batch[text_column_name]])

        with torch.no_grad():
            if prefix is not None:
                decoder_input_ids = torch.tensor(
                    [prefix] * input_features.shape[0], device="cuda"
                )
                predicted_ids = model.generate(
                    input_features, decoder_input_ids=decoder_input_ids, max_length=225
                )
            else:
                predicted_ids = model.generate(
                    input_features,
                    language=args.language,
                    task="transcribe",
                    max_length=225,
                )
        transcriptions = processor.tokenizer.batch_decode(
            predicted_ids, skip_special_tokens=True
        )
        predictions.extend(transcriptions)
        norm_predictions.extend([whisper_norm(t) for t in transcriptions])
        return {}

    dataset.map(map_to_pred, batched=True, batch_size=args.batch_size)

    result = {
        "dataset": dataset_name,
        "config": config_name,
        "dialect": dialect,
        "snr_db": args.snr_db,
        "n_samples": len(references),
        "wer": round(100 * wer_metric.compute(references=references, predictions=predictions), 2),
        "cer": round(100 * cer_metric.compute(references=references, predictions=predictions), 2),
        "norm_wer": round(
            100 * wer_metric.compute(references=norm_references, predictions=norm_predictions), 2
        ),
        "norm_cer": round(
            100 * cer_metric.compute(references=norm_references, predictions=norm_predictions), 2
        ),
    }
    print(
        f"{dataset_name}/{config_name} (dialect={dialect}, n={result['n_samples']}): "
        f"wer={result['wer']} cer={result['cer']} "
        f"norm_wer={result['norm_wer']} norm_cer={result['norm_cer']}"
    )

    tag = model_tag(args)

    # Always persist the raw per-sample predictions/references (id + un-normalized text),
    # not just the aggregate metrics above - normalize_formosan_text() has changed once
    # already (a punctuation char turned out to be meaningful orthography for some
    # dialects, not sentence punctuation) and will likely change again as new cases turn
    # up. Without the raw generated text saved somewhere, fixing the normalizer can't fix
    # already-computed norm_wer/norm_cer without re-running generation from scratch.
    raw_dir = f"{args.output_dir}/raw_predictions"
    os.system(f"mkdir -p {raw_dir}")
    raw_path = (
        f"{raw_dir}/{dataset_name.replace('/', '_')}_{config_name}_"
        f"{args.split}_{tag.replace('/', '_')}.json"
    )
    with open(raw_path, "w") as f:
        json.dump(
            {
                "dataset": dataset_name,
                "config": config_name,
                "dialect": dialect,
                "samples": [
                    {"id": i, "reference": ref, "prediction": pred}
                    for i, ref, pred in zip(ids, references, predictions)
                ],
            },
            f,
            ensure_ascii=False,
        )

    if args.log_predictions:
        os.system(f"mkdir -p {args.output_dir}")
        base = (
            f"{args.output_dir}/{dataset_name.replace('/', '_')}_{config_name}_"
            f"{args.split}_{tag.replace('/', '_')}"
        )
        display_ids = [i if i is not None else str(n) for n, i in enumerate(ids)]

        word_alignment = jiwer.process_words(norm_references, norm_predictions)
        with open(f"{base}_wer_alignment.txt", "w") as f:
            f.write(visualize_alignment_with_ids(word_alignment, display_ids, skip_correct=True))

        char_alignment = jiwer.process_characters(norm_references, norm_predictions)
        with open(f"{base}_cer_alignment.txt", "w") as f:
            f.write(visualize_alignment_with_ids(char_alignment, display_ids, skip_correct=True))

    return result


def main(args):
    model, processor = load_model_and_processor(args)

    noise_pool = None
    if args.snr_db is not None:
        print(f"Loading noise pool from {args.noise_dataset} for SNR={args.snr_db}dB mixing...")
        noise_pool = load_noise_pool(args.noise_dataset)
        print(f"Loaded {len(noise_pool)} noise clips.")

    results = []
    for dataset_name in args.datasets:
        configs = [args.config] if args.config else get_dataset_config_names(dataset_name)
        for config_name in configs:
            result = evaluate_config(
                args, model, processor, dataset_name, config_name, noise_pool=noise_pool
            )
            if result is not None:
                results.append(result)

    if not results:
        print("No results (every config was skipped).")
        return

    os.system(f"mkdir -p {args.output_dir}")
    summary_path = f"{args.output_dir}/summary_{model_tag(args).replace('/', '_')}.csv"
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("\n=== per-dataset macro-average (mean of each dialect's own WER) ===")
    for dataset_name in args.datasets:
        rows = [r for r in results if r["dataset"] == dataset_name]
        if not rows:
            continue
        mean_wer = sum(r["wer"] for r in rows) / len(rows)
        mean_norm_wer = sum(r["norm_wer"] for r in rows) / len(rows)
        print(
            f"{dataset_name}: {len(rows)} dialects, mean_wer={mean_wer:.2f}, "
            f"mean_norm_wer={mean_norm_wer:.2f}"
        )

    print("\n=== overall macro-average across all dialects/datasets ===")
    mean_wer = sum(r["wer"] for r in results) / len(results)
    mean_norm_wer = sum(r["norm_wer"] for r in results) / len(results)
    print(f"{len(results)} dialects total, mean_wer={mean_wer:.2f}, mean_norm_wer={mean_norm_wer:.2f}")
    print(f"\nPer-dialect summary written to {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate a Whisper checkpoint on every dialect config of one or "
        "more Formosan datasets, reporting per-dialect WER/CER (raw and normalized). "
        "Supports two conditioning modes: 'dialect_token' for checkpoints fine-tuned "
        "with train/fine-tune_on_formosan_dialects.py (forces each row's own added "
        "<|{lang_code}|> token), and 'iso_placeholder' for baseline models that "
        "condition every dialect on a single placeholder language (e.g. "
        "ILRDF/whisper-large-v2-formosan-all, which uses language='id' for everything)."
    )

    parser.add_argument(
        "--is_public_repo",
        required=False,
        default=True,
        type=lambda x: (str(x).lower() == "true"),
        help="If the model is available for download on huggingface.",
    )
    parser.add_argument(
        "--hf_model",
        type=str,
        required=False,
        default="openai/whisper-tiny",
        help="Huggingface model name. Example: openai/whisper-tiny",
    )
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        required=False,
        default=".",
        help="Folder with the model weights/config (used when --is_public_repo=False), "
        "e.g. a Seq2SeqTrainer checkpoint-N directory.",
    )
    parser.add_argument(
        "--processor_dir",
        type=str,
        required=False,
        default=None,
        help="Folder with the tokenizer/processor files (used when --is_public_repo="
        "False). Defaults to --ckpt_dir's parent, matching where "
        "train/fine-tune_on_formosan_dialects.py saves processor.save_pretrained() "
        "(once, at the training run's output_dir) relative to its per-epoch "
        "checkpoint-N subdirectories.",
    )
    parser.add_argument(
        "--conditioning",
        type=str,
        choices=["dialect_token", "iso_placeholder"],
        default="dialect_token",
        help="'dialect_token' forces each row's own added <|lang_code|> token (for "
        "checkpoints fine-tuned with train/fine-tune_on_formosan_dialects.py). "
        "'iso_placeholder' instead calls generate(language=--language, task='transcribe') "
        "uniformly for every dialect, for baseline models with no per-dialect tokens.",
    )
    parser.add_argument(
        "--language",
        type=str,
        required=False,
        default="id",
        help="For --conditioning dialect_token: placeholder Whisper language used only "
        "to build a valid prefix-token template (to read off the "
        "<|startoftranscript|>/<|transcribe|>/<|notimestamps|> token ids) - does not "
        "identify the dialect being evaluated, that comes from each row's own lang_code. "
        "For --conditioning iso_placeholder: the actual language forced for every row "
        "(e.g. 'id', matching how ILRDF/whisper-large-v2-formosan-all was trained).",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        required=False,
        default=["formospeech/klokah", "formospeech/ithuan_formosan"],
        help="HF dataset repos to evaluate on. Every config (dialect) of each is "
        "evaluated automatically unless --config restricts it to one.",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=False,
        default=None,
        help="Restrict evaluation to a single config (dialect), e.g. 'ami-x-frng'. By "
        "default every config of each --datasets entry is evaluated.",
    )
    parser.add_argument(
        "--split",
        type=str,
        required=False,
        default="eval",
        help="Split of the dataset. Eg. 'eval'",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        required=False,
        default=16,
        help="Number of samples to go through each streamed batch.",
    )
    parser.add_argument(
        "--snr_db",
        type=float,
        required=False,
        default=None,
        help="If set, additively mix in a random clip from --noise_dataset at this "
        "SNR (dB) before evaluating each sample - tests robustness to noisy audio. "
        "Omit (default) to evaluate on clean audio as usual.",
    )
    parser.add_argument(
        "--noise_dataset",
        type=str,
        required=False,
        default="bilguun/musan-noise",
        help="HF dataset of raw noise clips (single 'audio' column) to draw from when "
        "--snr_db is set - the raw MUSAN noise subset by default (not a pre-mixed "
        "derivative), loaded once and reused across all configs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        required=False,
        default=0,
        help="RNG seed for noise clip selection/placement when --snr_db is set, for "
        "reproducibility across runs of the same config.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=False,
        default="predictions_dir",
        help="Output directory for the per-dialect summary CSV and the raw per-sample "
        "predictions (always written, under output_dir/raw_predictions/) - and, if "
        "--log_predictions, the word/character-level alignments.",
    )
    parser.add_argument(
        "--log_predictions",
        required=False,
        default=False,
        type=lambda x: (str(x).lower() == "true"),
        help="If True, also write, per dialect, to --output_dir: a word-level/WER "
        "alignment (_wer_alignment.txt) and a character-level/CER alignment "
        "(_cer_alignment.txt), each showing only the mismatching samples' "
        "substitutions/deletions/insertions, headed by their dataset row id. Can be "
        "large across all configs. The raw per-sample predictions "
        "(output_dir/raw_predictions/) are saved either way.",
    )

    args = parser.parse_args()
    main(args)
