import argparse
import os
from pathlib import Path

import torch
from datasets import Audio, load_dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor

import evaluate
from whisper_finetune_formosan.text_normalizer import normalize_formosan_text as whisper_norm

wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")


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


def normalise(batch):
    batch["norm_text"] = whisper_norm(get_text(batch))
    return batch


def main(args):
    if args.is_public_repo == False:
        os.system(f"mkdir -p {args.temp_ckpt_folder}")
        ckpt_dir_parent = str(Path(args.ckpt_dir).parent)
        os.system(f"cp {ckpt_dir_parent}/added_tokens.json {ckpt_dir_parent}/normalizer.json \
        {ckpt_dir_parent}/preprocessor_config.json {ckpt_dir_parent}/special_tokens_map.json \
        {ckpt_dir_parent}/tokenizer_config.json {ckpt_dir_parent}/merges.txt \
        {ckpt_dir_parent}/vocab.json {args.ckpt_dir}/config.json  {args.ckpt_dir}/model.safetensors \
        {args.ckpt_dir}/generation_config.json \
        {args.ckpt_dir}/training_args.bin {args.temp_ckpt_folder}")
        model_id = args.temp_ckpt_folder
    else:
        model_id = args.hf_model

    processor = WhisperProcessor.from_pretrained(
        model_id, language=args.language, task="transcribe"
    )
    model = WhisperForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
    ).to("cuda")

    dataset = load_dataset(
        args.dataset,
        args.config,
        split=args.split,
    )

    # The dialect being evaluated comes from whatever lang_code this config's rows
    # actually carry (falls back to --config if the dataset has no lang_code column).
    # forced_decoder_ids forces the model to use that dialect's own added language token
    # (e.g. <|ami-x-frng|>) instead of letting it guess - see
    # train/fine-tune_on_formosan_dialects.py for how that token was added.
    dialect = dataset["lang_code"][0] if "lang_code" in dataset.column_names else args.config
    lang_token = f"<|{dialect}|>"
    lang_token_id = processor.tokenizer.convert_tokens_to_ids(lang_token)
    if lang_token_id == processor.tokenizer.unk_token_id:
        raise ValueError(
            f"'{lang_token}' is not a token in this checkpoint's tokenizer. Make sure "
            "--hf_model/--ckpt_dir points at a checkpoint fine-tuned with "
            "train/fine-tune_on_formosan_dialects.py (which adds one such token per "
            "dialect), and that --dataset/--config identify a dialect it was trained on."
        )
    _, _, transcribe_token_id, notimestamps_token_id = processor.tokenizer.prefix_tokens
    # transformers flags forced_decoder_ids as deprecated in favor of generate(language=,
    # task=), but those only accept Whisper's own ~99 built-in language codes - there's no
    # alternative for a dialect token we added ourselves, so this is unavoidable here.
    forced_decoder_ids = [
        (1, lang_token_id),
        (2, transcribe_token_id),
        (3, notimestamps_token_id),
    ]

    text_column_name = get_text_column_names(dataset.column_names)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
    dataset = dataset.map(normalise, num_proc=2)

    predictions = []
    references = []
    norm_predictions = []
    norm_references = []

    def map_to_pred(batch):
        audios = batch["audio"]
        input_features = processor(
            [audio["array"] for audio in audios],
            sampling_rate=audios[0]["sampling_rate"],
            return_tensors="pt",
        ).input_features

        references.extend(batch[text_column_name])
        norm_references.extend(batch["norm_text"])

        with torch.no_grad():
            predicted_ids = model.generate(
                input_features.to("cuda", dtype=torch.bfloat16),
                forced_decoder_ids=forced_decoder_ids,
            )
        transcriptions = processor.batch_decode(predicted_ids, skip_special_tokens=True)
        predictions.extend(transcriptions)
        norm_predictions.extend(
            [whisper_norm(transcription) for transcription in transcriptions]
        )
        return {}

    dataset.map(map_to_pred, batched=True, batch_size=args.batch_size)

    wer = wer_metric.compute(references=references, predictions=predictions)
    wer = round(100 * wer, 2)
    cer = cer_metric.compute(references=references, predictions=predictions)
    cer = round(100 * cer, 2)
    norm_wer = wer_metric.compute(
        references=norm_references, predictions=norm_predictions
    )
    norm_wer = round(100 * norm_wer, 2)
    norm_cer = cer_metric.compute(
        references=norm_references, predictions=norm_predictions
    )
    norm_cer = round(100 * norm_cer, 2)

    print("\nDIALECT: ", dialect)
    print("WER : ", wer)
    print("CER : ", cer)
    print("\nNORMALIZED WER : ", norm_wer)
    print("NORMALIZED CER : ", norm_cer)

    os.system(f"mkdir -p {args.output_dir}")
    dset = args.dataset.replace("/", "_") + "_" + args.config + "_" + args.split
    op_file = args.output_dir + "/" + dset
    if args.is_public_repo:
        op_file = op_file + "_" + args.hf_model.replace("/", "_")
    else:
        op_file = op_file + "_" + args.ckpt_dir.split("/")[-1].replace("/", "_")
    result_file = open(op_file, "w")
    result_file.write("DIALECT: " + dialect + "\n")
    result_file.write("\nWER: " + str(wer) + "\n")
    result_file.write("CER: " + str(cer) + "\n")
    result_file.write("\nNORMALIZED WER: " + str(norm_wer) + "\n")
    result_file.write("NORMALIZED CER: " + str(norm_cer) + "\n\n\n")

    for ref, hyp in zip(norm_references, norm_predictions):
        result_file.write("REF: " + ref + "\n")
        result_file.write("HYP: " + hyp + "\n")
        result_file.write(
            "------------------------------------------------------" + "\n"
        )
    result_file.close()

    if args.is_public_repo == False:
        os.system(f"rm -r {args.temp_ckpt_folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate a checkpoint fine-tuned with "
        "train/fine-tune_on_formosan_dialects.py on one dialect config of a Formosan "
        "dataset. The model is forced (via forced_decoder_ids) to use that dialect's own "
        "added language token, e.g. <|ami-x-frng|>, instead of guessing it."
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
        help="Folder with the pytorch_model.bin file",
    )
    parser.add_argument(
        "--temp_ckpt_folder",
        type=str,
        required=False,
        default="temp_dir",
        help="Path to create a temporary folder containing the model and related files needed for inference",
    )
    parser.add_argument(
        "--language",
        type=str,
        required=False,
        default="id",
        help="Placeholder Whisper language used only to build a valid prefix-token "
        "template (to read off the <|transcribe|>/<|notimestamps|> token ids). Does not "
        "identify the dialect being evaluated - that comes from --dataset/--config's own "
        "lang_code.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=False,
        default="formospeech/klokah",
        help="Dataset from huggingface to evaluate the model on.",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=False,
        default="ami-x-frng",
        help="Config (dialect) of the dataset, e.g. 'ami-x-frng'.",
    )
    parser.add_argument(
        "--split",
        type=str,
        required=False,
        default="eval",
        help="Split of the dataset. Eg. 'eval'",
    )
    parser.add_argument(
        "--device",
        type=int,
        required=False,
        default=0,
        help="The device to run the pipeline on. -1 for CPU, 0 for the first GPU (default) and so on.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        required=False,
        default=16,
        help="Number of samples to go through each streamed batch.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=False,
        default="predictions_dir",
        help="Output directory for the predictions and hypotheses generated.",
    )

    args = parser.parse_args()
    main(args)
