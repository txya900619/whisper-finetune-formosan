import argparse
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Union

from datetime import timedelta

from accelerate import PartialState
import numpy as np
import torch

# datasets.Dataset.map(num_proc>1) forks worker processes; if torch has already
# spun up its OpenMP thread pool beforehand (e.g. from a prior tensor op), those
# forked workers can deadlock at 0% forever. Capping to 1 thread before anything
# else runs avoids that - this only affects CPU-side ops, not the GPU training loop.
torch.set_num_threads(1)
import torch.nn as nn
import torch.nn.functional as F
from datasets import (
    Audio,
    DatasetDict,
    concatenate_datasets,
    get_dataset_config_names,
    load_dataset,
)
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperTokenizer,
)

import evaluate
from whisper_finetune_formosan.lang_codes import FORMOSAN_LANG_CODES, SORTED_LANG_CODES

#######################     ARGUMENT PARSING        #########################

parser = argparse.ArgumentParser(
    description="EXPERIMENTAL variant of fine-tune_on_formosan_dialects.py that adds an "
    "auxiliary language-identification (LID) loss on top of the ASR loss: a linear head "
    "reads the mean-pooled encoder output and is trained to classify which of the 42 "
    "Formosan dialects the audio belongs to, with cross-entropy added to the seq2seq loss "
    "at a low weight. This is an A/B-test companion to the baseline script, not a "
    "replacement - the decoder is still conditioned on the true lang_code via a prompt "
    "exactly as in the baseline, since the target dialect is known at inference time for "
    "this project. Only use this if you actually want to compare whether the auxiliary "
    "LID loss improves WER over the baseline; see the survey notes in the PR/chat for why "
    "results are dataset-dependent in the literature."
)
parser.add_argument(
    "--model_name",
    type=str,
    required=False,
    default="openai/whisper-large-v3",
    help="Huggingface model name to fine-tune. Eg: openai/whisper-large-v3",
)
parser.add_argument(
    "--language",
    type=str,
    required=False,
    default="id",
    help="Placeholder Whisper language used only to initialize the tokenizer/processor.",
)
parser.add_argument(
    "--sampling_rate",
    type=int,
    required=False,
    default=16000,
    help="Sampling rate of audios.",
)
parser.add_argument(
    "--num_proc",
    type=int,
    required=False,
    default=8,
    help="Number of parallel jobs to run. Helps parallelize the dataset prep stage.",
)
parser.add_argument(
    "--train_strategy",
    type=str,
    required=False,
    default="epoch",
    help="Training strategy. Choose between steps and epoch.",
)
parser.add_argument(
    "--learning_rate",
    type=float,
    required=False,
    default=7.5e-5,
    help="Learning rate for the fine-tuning process.",
)
parser.add_argument(
    "--warmup_ratio", type=float, required=False, default=0.1, help="Warmup ratio."
)
parser.add_argument(
    "--train_batchsize",
    type=int,
    required=False,
    default=48,
    help="Batch size during the training phase.",
)
parser.add_argument(
    "--eval_batchsize",
    type=int,
    required=False,
    default=32,
    help="Batch size during the evaluation phase.",
)
parser.add_argument(
    "--num_epochs",
    type=int,
    required=False,
    default=4,
    help="Number of epochs to train for.",
)
parser.add_argument(
    "--num_steps",
    type=int,
    required=False,
    default=100000,
    help="Number of steps to train for.",
)
parser.add_argument(
    "--resume_from_ckpt",
    type=str,
    required=False,
    default=None,
    help="Path to a trained checkpoint to resume training from. lid_head starts from a "
    "fresh random init right after --model_name is loaded; if that checkpoint dir also "
    "has lid_head weights saved (i.e. it's an earlier checkpoint from this same script), "
    "the Trainer's own resume logic will overwrite that random init with the saved one.",
)
parser.add_argument(
    "--output_dir",
    type=str,
    required=False,
    default="output_model_dir",
    help="Output directory for the checkpoints generated.",
)
parser.add_argument(
    "--train_datasets",
    type=str,
    nargs="+",
    required=False,
    default=[
        "formospeech/ntu_formosan_corpus",
        "formospeech/ilrdf_dicts",
        "formospeech/klokah",
        "formospeech/ithuan_formosan",
    ],
    help="HF dataset repos to train on. Every config (dialect) of every dataset's "
    "'train' split is loaded and concatenated.",
)
parser.add_argument(
    "--eval_datasets",
    type=str,
    nargs="+",
    required=False,
    default=["formospeech/klokah", "formospeech/ithuan_formosan"],
    help="HF dataset repos to evaluate on. Every config (dialect) of every dataset's "
    "'eval' split is loaded and concatenated.",
)
parser.add_argument(
    "--use_lang_code_prompt",
    type=lambda x: str(x).lower() == "true",
    required=False,
    default=True,
    help="If True (default), also prepend each example's own lang_code as a Whisper "
    "prompt, same as the baseline script. Keep this on unless you specifically want to "
    "measure the LID head in isolation, without also telling the decoder the answer.",
)
parser.add_argument(
    "--lid_loss_weight",
    type=float,
    required=False,
    default=0.1,
    help="Weight of the auxiliary LID cross-entropy loss added to the seq2seq loss. "
    "Kept small by default so the auxiliary task regularizes the encoder without "
    "dominating the primary ASR objective.",
)
parser.add_argument(
    "--gradient_accumulation_steps",
    type=int,
    required=False,
    default=1,
    help="Number of gradient accumulation steps.",
)

args = parser.parse_args()

if args.train_strategy not in ["steps", "epoch"]:
    raise ValueError("The train strategy should be either steps and epoch.")

if len(args.train_datasets) == 0:
    raise ValueError("No train dataset has been passed")
if len(args.eval_datasets) == 0:
    raise ValueError("No evaluation dataset has been passed")

print("\n\n+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n")
print("ARGUMENTS OF INTEREST:")
print(vars(args))
print("\n\n+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n")

gradient_checkpointing = False
freeze_feature_encoder = False
freeze_encoder = False

LANG_CODE_TO_ID = {code: i for i, code in enumerate(SORTED_LANG_CODES)}


#############################       MODEL LOADING       #####################################

feature_extractor = WhisperFeatureExtractor.from_pretrained(args.model_name)
tokenizer = WhisperTokenizer.from_pretrained(
    args.model_name, language=args.language, task="transcribe"
)
processor = WhisperProcessor.from_pretrained(
    args.model_name, language=args.language, task="transcribe"
)

model = WhisperForConditionalGeneration.from_pretrained(
    args.model_name,
    attn_implementation="sdpa",
)

if model.config.decoder_start_token_id is None:
    raise ValueError(
        "Make sure that config.decoder_start_token_id is correctly defined"
    )

if freeze_feature_encoder:
    model.freeze_feature_encoder()

if freeze_encoder:
    model.freeze_encoder()
    model.model.encoder.gradient_checkpointing = False


model.config.forced_decoder_ids = None
model.config.suppress_tokens = []

if gradient_checkpointing:
    model.config.use_cache = False

# Auxiliary LID head: mean-pool the encoder output over time, classify into one of the
# known Formosan dialects. Plugged in as a plain submodule so it is picked up by
# model.parameters()/state_dict() automatically; see LIDSeq2SeqTrainer.compute_loss below
# for how it is actually used.
model_dtype = next(model.parameters()).dtype
model.lid_head = nn.Linear(model.config.d_model, len(SORTED_LANG_CODES)).to(
    dtype=model_dtype
)


############################        DATASET LOADING AND PREP        ##########################


def load_all_configs(dataset_names, split):
    combined_dataset = []
    for ds in dataset_names:
        for config_name in get_dataset_config_names(ds):
            if config_name not in FORMOSAN_LANG_CODES:
                print(
                    f"WARNING: {ds} config '{config_name}' is not a known Formosan "
                    "lang_code - loading it anyway, but double check its naming."
                )
            try:
                dataset = load_dataset(ds, config_name, split=split)
            except ValueError:
                print(f"{ds} config '{config_name}' has no '{split}' split, skipping.")
                continue

            none_audio_dataset = dataset.filter(lambda x: x["audio"] is None)
            if len(none_audio_dataset) > 0:
                print(
                    f"{ds} config '{config_name}' split '{split}' has "
                    f"{len(none_audio_dataset)} samples with no audio, dropping them."
                )
                dataset = dataset.filter(lambda x: x["audio"] is not None)

            dataset = dataset.cast_column("audio", Audio(args.sampling_rate))
            dataset = dataset.rename_column("text", "sentence")
            dataset = dataset.remove_columns(
                set(dataset.features.keys()) - {"audio", "sentence", "lang_code"}
            )
            combined_dataset.append(dataset)

    ds_to_return = concatenate_datasets(combined_dataset)
    ds_to_return = ds_to_return.shuffle(seed=22)
    return ds_to_return


def prepare_dataset(batch):
    # load and (possibly) resample audio data to 16kHz
    audio = batch["audio"]

    # compute log-Mel input features from input audio array
    batch["input_features"] = processor.feature_extractor(
        audio["array"], sampling_rate=audio["sampling_rate"]
    ).input_features[0]
    # compute input length of audio sample in seconds
    batch["input_length"] = len(audio["array"]) / audio["sampling_rate"]

    # encode target text to label ids
    batch["labels"] = processor.tokenizer(batch["sentence"]).input_ids

    if args.use_lang_code_prompt:
        prompt = processor.get_prompt_ids(batch["lang_code"])
        batch["labels"] = np.concatenate((prompt, batch["labels"]))

    batch["lang_label"] = LANG_CODE_TO_ID.get(batch["lang_code"], -100)
    return batch


max_label_length = model.config.max_target_positions
min_input_length = 0.0
max_input_length = 30.0


def is_in_length_range(length, labels):
    return (
        min_input_length < length < max_input_length
        and 0 < len(labels) < max_label_length
    )


print("DATASET PREPARATION IN PROGRESS...")
raw_dataset = DatasetDict()

# torchrun --nproc_per_node=N starts N independent copies of this whole script (one per
# GPU rank), so without this guard every rank would redundantly re-run the entire dataset
# load + .map(num_proc=args.num_proc) + .filter() pipeline in parallel - up to
# N * args.num_proc worker processes all competing for the same CPU/disk at once. Letting
# only the main process (local rank 0) do the work first means it alone builds the on-disk
# Arrow cache; every other rank then hits that same cache via datasets' fingerprinting and
# skips straight to reading the result instead of recomputing it.
with PartialState(timeout=timedelta(hours=4)).main_process_first():
    raw_dataset["train"] = load_all_configs(args.train_datasets, "train")
    raw_dataset["eval"] = load_all_configs(args.eval_datasets, "eval")

    raw_dataset = raw_dataset.map(prepare_dataset, num_proc=args.num_proc)

    raw_dataset = raw_dataset.filter(
        is_in_length_range,
        input_columns=["input_length", "labels"],
        num_proc=args.num_proc,
    )

###############################     DATA COLLATOR AND METRIC DEFINITION     ########################


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        # split inputs and labels since they have to be of different lengths and need different padding methods
        # first treat the audio inputs by simply returning torch tensors
        input_features = [
            {"input_features": feature["input_features"]} for feature in features
        ]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        # get the tokenized label sequences
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        # pad the labels to max length
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # replace padding with -100 to ignore loss correctly
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # if bos token is appended in previous tokenization step,
        # cut bos token here as it's append later anyways
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        batch["lang_labels"] = torch.tensor(
            [feature["lang_label"] for feature in features], dtype=torch.long
        )

        return batch


data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
print("DATASET PREPARATION COMPLETED")


metric = evaluate.load("wer")


def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids

    # replace -100 with the pad_token_id
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

    # we do not want to group tokens when computing the metrics
    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    wer = 100 * metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer}


###############################     TRAINING ARGS, LID TRAINER AND TRAINING      ############################


class LIDSeq2SeqTrainer(Seq2SeqTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        lang_labels = inputs.pop("lang_labels", None)
        outputs = model(**inputs)
        loss = outputs.loss

        if lang_labels is not None:
            pooled = outputs.encoder_last_hidden_state.mean(dim=1)
            lid_logits = model.lid_head(pooled.to(model.lid_head.weight.dtype))
            # lang_labels is -100 for any lang_code outside FORMOSAN_LANG_CODES;
            # cross_entropy's default ignore_index already skips those.
            lid_loss = F.cross_entropy(lid_logits.float(), lang_labels)
            loss = loss + args.lid_loss_weight * lid_loss

        return (loss, outputs) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None, **gen_kwargs):
        # Seq2SeqTrainer.prediction_step calls model(**inputs)/model.generate(**inputs)
        # directly rather than going through compute_loss, so "lang_labels" has to be
        # stripped here too - Whisper's forward()/generate() don't accept it, and the
        # eval-time WER/loss reporting doesn't need the auxiliary LID loss anyway.
        inputs = {k: v for k, v in inputs.items() if k != "lang_labels"}
        return super().prediction_step(
            model, inputs, prediction_loss_only, ignore_keys=ignore_keys, **gen_kwargs
        )

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        # The standard eval_loop (prediction_step above) only reports WER - it can't also
        # surface lid_head's predictions without corrupting the text-generation metrics
        # path, so LID accuracy is computed as a completely separate pass over the same
        # eval set, then merged into the metrics dict returned/logged here.
        metrics = super().evaluate(
            eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix
        )
        lid_accuracy = self._compute_lid_accuracy(eval_dataset or self.eval_dataset)
        metrics[f"{metric_key_prefix}_lid_accuracy"] = lid_accuracy
        self.log({f"{metric_key_prefix}_lid_accuracy": lid_accuracy})
        return metrics

    def _compute_lid_accuracy(self, dataset):
        dataloader = self.get_eval_dataloader(dataset)
        model = self.model
        was_training = model.training
        model.eval()

        correct = torch.tensor(0, device=self.args.device)
        total = torch.tensor(0, device=self.args.device)
        with torch.no_grad():
            for inputs in dataloader:
                inputs = self._prepare_inputs(inputs)
                lang_labels = inputs.get("lang_labels")
                if lang_labels is None:
                    continue
                encoder_outputs = model.get_encoder()(inputs["input_features"])
                pooled = encoder_outputs.last_hidden_state.mean(dim=1)
                lid_logits = model.lid_head(pooled.to(model.lid_head.weight.dtype))
                preds = lid_logits.argmax(dim=-1)
                mask = lang_labels != -100
                correct += (preds[mask] == lang_labels[mask]).sum()
                total += mask.sum()

        # sum each process's local counts across all DDP ranks before dividing, so the
        # reported accuracy covers the whole eval set, not just one rank's shard of it.
        correct, total = self.accelerator.gather_for_metrics((correct, total))
        if was_training:
            model.train()

        total_sum = total.sum().item()
        return correct.sum().item() / total_sum if total_sum > 0 else 0.0


if args.train_strategy == "epoch":
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.train_batchsize,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_ratio,
        gradient_checkpointing=gradient_checkpointing,
        bf16=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        num_train_epochs=args.num_epochs,
        save_total_limit=10,
        per_device_eval_batch_size=args.eval_batchsize,
        predict_with_generate=True,
        generation_max_length=225,
        logging_steps=500,
        report_to=["wandb"],
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        optim="adamw_torch",
        dataloader_num_workers=16,
        max_grad_norm=1.0,
        # "lang_label" (singular) must match the raw dataset column name exactly - the
        # Trainer prunes any dataset column not in the model's forward() signature or in
        # label_names *before* the data collator ever runs, so this is what keeps the
        # per-example lang id alive long enough for the collator to batch it into
        # "lang_labels" (plural).
        label_names=["labels", "lang_label"],
    )

elif args.train_strategy == "steps":
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.train_batchsize,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_ratio,
        gradient_checkpointing=gradient_checkpointing,
        bf16=True,
        eval_strategy="steps",
        eval_steps=800,
        save_strategy="steps",
        save_steps=800,
        max_steps=args.num_steps,
        save_total_limit=10,
        per_device_eval_batch_size=args.eval_batchsize,
        predict_with_generate=True,
        generation_max_length=225,
        logging_steps=500,
        report_to=["wandb"],
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        optim="adamw_torch",
        dataloader_num_workers=16,
        # "lang_label" (singular) must match the raw dataset column name exactly - the
        # Trainer prunes any dataset column not in the model's forward() signature or in
        # label_names *before* the data collator ever runs, so this is what keeps the
        # per-example lang id alive long enough for the collator to batch it into
        # "lang_labels" (plural).
        label_names=["labels", "lang_label"],
    )

trainer = LIDSeq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=raw_dataset["train"],
    eval_dataset=raw_dataset["eval"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    processing_class=processor.feature_extractor,
)

processor.save_pretrained(training_args.output_dir)
with open(os.path.join(training_args.output_dir, "lang_code_to_id.json"), "w") as f:
    json.dump(LANG_CODE_TO_ID, f, ensure_ascii=False, indent=2)

print("TRAINING IN PROGRESS...")
trainer.train(resume_from_checkpoint=args.resume_from_ckpt)
print("DONE TRAINING")
