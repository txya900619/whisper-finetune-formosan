import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Union

from datetime import timedelta

from accelerate import PartialState
import torch

# datasets.Dataset.map(num_proc>1) forks worker processes; if torch has already
# spun up its OpenMP thread pool beforehand (e.g. from a prior tensor op), those
# forked workers can deadlock at 0% forever. Capping to 1 thread before anything
# else runs avoids that - this only affects CPU-side ops, not the GPU training loop.
torch.set_num_threads(1)
from datasets import Audio, DatasetDict, concatenate_datasets, load_dataset
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperTokenizer,
)

import evaluate

#######################     ARGUMENT PARSING        #########################

parser = argparse.ArgumentParser(
    description="Fine-tuning script for Whisper Models of various sizes."
)
parser.add_argument(
    "--model_name",
    type=str,
    required=False,
    default="openai/whisper-small",
    help="Huggingface model name to fine-tune. Eg: openai/whisper-small",
)
parser.add_argument(
    "--language",
    type=str,
    required=False,
    default="Hindi",
    help="Language the model is being adapted to in Camel case.",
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
    default=2,
    help="Number of parallel jobs to run. Helps parallelize the dataset prep stage.",
)
parser.add_argument(
    "--train_strategy",
    type=str,
    required=False,
    default="steps",
    help="Training strategy. Choose between steps and epoch.",
)
parser.add_argument(
    "--learning_rate",
    type=float,
    required=False,
    default=1.75e-5,
    help="Learning rate for the fine-tuning process.",
)
parser.add_argument(
    "--warmup_steps",
    type=int,
    required=False,
    default=0,
    help="Number of warmup steps.",
)
parser.add_argument(
    "--warmup_ratio", type=float, required=False, default=0.0, help="Warmup ratio."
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
    default=20,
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
    help="Path to a trained checkpoint to resume training from.",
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
    required=True,
    default=[],
    help="List of datasets to be used for training.",
)
parser.add_argument(
    "--train_dataset_configs",
    type=str,
    nargs="+",
    required=True,
    default=[],
    help="List of training dataset configs. Eg. 'hi' for the Hindi part of Common Voice",
)
parser.add_argument(
    "--train_dataset_splits",
    type=str,
    nargs="+",
    required=True,
    default=[],
    help="List of training dataset splits. Eg. 'train' for the train split of Common Voice",
)
parser.add_argument(
    "--train_dataset_text_columns",
    type=str,
    nargs="+",
    required=True,
    default=[],
    help="Text column name of each training dataset. Eg. 'sentence' for Common Voice",
)
parser.add_argument(
    "--eval_datasets",
    type=str,
    nargs="+",
    required=True,
    default=[],
    help="List of datasets to be used for evaluation.",
)
parser.add_argument(
    "--eval_dataset_configs",
    type=str,
    nargs="+",
    required=True,
    default=[],
    help="List of evaluation dataset configs. Eg. 'hi_in' for the Hindi part of Google Fleurs",
)
parser.add_argument(
    "--eval_dataset_splits",
    type=str,
    nargs="+",
    required=True,
    default=[],
    help="List of evaluation dataset splits. Eg. 'test' for the test split of Common Voice",
)
parser.add_argument(
    "--eval_dataset_text_columns",
    type=str,
    nargs="+",
    required=True,
    default=[],
    help="Text column name of each evaluation dataset. Eg. 'transcription' for Google Fleurs",
)

args = parser.parse_args()

if args.train_strategy not in ["steps", "epoch"]:
    raise ValueError("The train strategy should be either steps and epoch.")

if len(args.train_datasets) == 0:
    raise ValueError("No train dataset has been passed")
if len(args.eval_datasets) == 0:
    raise ValueError("No evaluation dataset has been passed")

if len(args.train_datasets) != len(args.train_dataset_configs):
    raise ValueError(
        f"Ensure that the number of entries in the list of train_datasets equals the number of entries in the list of train_dataset_configs. Received {len(args.train_datasets)} entries for train_datasets and {len(args.train_dataset_configs)} for train_dataset_configs."
    )
if len(args.eval_datasets) != len(args.eval_dataset_configs):
    raise ValueError(
        f"Ensure that the number of entries in the list of eval_datasets equals the number of entries in the list of eval_dataset_configs. Received {len(args.eval_datasets)} entries for eval_datasets and {len(args.eval_dataset_configs)} for eval_dataset_configs."
    )

if len(args.train_datasets) != len(args.train_dataset_splits):
    raise ValueError(
        f"Ensure that the number of entries in the list of train_datasets equals the number of entries in the list of train_dataset_splits. Received {len(args.train_datasets)} entries for train_datasets and {len(args.train_dataset_splits)} for train_dataset_splits."
    )
if len(args.eval_datasets) != len(args.eval_dataset_splits):
    raise ValueError(
        f"Ensure that the number of entries in the list of eval_datasets equals the number of entries in the list of eval_dataset_splits. Received {len(args.eval_datasets)} entries for eval_datasets and {len(args.eval_dataset_splits)} for eval_dataset_splits."
    )

if len(args.train_datasets) != len(args.train_dataset_text_columns):
    raise ValueError(
        f"Ensure that the number of entries in the list of train_datasets equals the number of entries in the list of train_dataset_text_columns. Received {len(args.train_datasets)} entries for train_datasets and {len(args.train_dataset_text_columns)} for train_dataset_text_columns."
    )
if len(args.eval_datasets) != len(args.eval_dataset_text_columns):
    raise ValueError(
        f"Ensure that the number of entries in the list of eval_datasets equals the number of entries in the list of eval_dataset_text_columns. Received {len(args.eval_datasets)} entries for eval_datasets and {len(args.eval_dataset_text_columns)} for eval_dataset_text_columns."
    )

print("\n\n+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n")
print("ARGUMENTS OF INTEREST:")
print(vars(args))
print("\n\n+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n")

gradient_checkpointing = True
freeze_feature_encoder = False
freeze_encoder = False

do_lower_case = False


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
    torch_dtype=torch.bfloat16,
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


############################        DATASET LOADING AND PREP        ##########################


def load_all_datasets(split):
    combined_dataset = []
    if split == "train":
        for i, ds in enumerate(args.train_datasets):
            dataset = load_dataset(
                ds, args.train_dataset_configs[i], split=args.train_dataset_splits[i]
            )
            dataset = dataset.cast_column("audio", Audio(args.sampling_rate))
            if args.train_dataset_text_columns[i] != "sentence":
                dataset = dataset.rename_column(
                    args.train_dataset_text_columns[i], "sentence"
                )
            dataset = dataset.remove_columns(
                set(dataset.features.keys()) - set(["audio", "sentence"])
            )
            combined_dataset.append(dataset)
    elif split == "eval":
        for i, ds in enumerate(args.eval_datasets):
            dataset = load_dataset(
                ds, args.eval_dataset_configs[i], split=args.eval_dataset_splits[i]
            )
            dataset = dataset.cast_column("audio", Audio(args.sampling_rate))
            if args.eval_dataset_text_columns[i] != "sentence":
                dataset = dataset.rename_column(
                    args.eval_dataset_text_columns[i], "sentence"
                )
            dataset = dataset.remove_columns(
                set(dataset.features.keys()) - set(["audio", "sentence"])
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

    # optional pre-processing steps
    transcription = batch["sentence"]
    if do_lower_case:
        transcription = transcription.lower()

    # encode target text to label ids
    batch["labels"] = processor.tokenizer(transcription).input_ids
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
    raw_dataset["train"] = load_all_datasets("train")
    raw_dataset["eval"] = load_all_datasets("eval")

    raw_dataset = raw_dataset.map(
        lambda x: {"sentence": x["sentence"].replace(" ,", ",")}, num_proc=args.num_proc
    )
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
        ).to(dtype=torch.bfloat16)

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


###############################     TRAINING ARGS AND TRAINING      ############################

if args.train_strategy == "epoch":
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.train_batchsize,
        gradient_accumulation_steps=1,
        learning_rate=args.learning_rate,
        # warmup_steps=args.warmup_steps,
        # warmup_steps=args.warmup_ratio,
        gradient_checkpointing=gradient_checkpointing,
        bf16=True,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        num_train_epochs=args.num_epochs,
        save_total_limit=10,
        per_device_eval_batch_size=args.eval_batchsize,
        predict_with_generate=True,
        generation_max_length=225,
        logging_steps=30,
        report_to=["wandb"],
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        optim="schedule_free_adamw",
        lr_scheduler_type="constant",
        # optim="adamw_torch",
        bf16_full_eval=True,
        max_grad_norm=0.5,
    )

elif args.train_strategy == "steps":
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.train_batchsize,
        gradient_accumulation_steps=1,
        learning_rate=args.learning_rate,
        # warmup_steps=args.warmup_steps,
        # warmup_steps=args.warmup_ratio,
        gradient_checkpointing=gradient_checkpointing,
        fp16=True,
        evaluation_strategy="steps",
        eval_steps=1000,
        save_strategy="steps",
        save_steps=1000,
        max_steps=args.num_steps,
        save_total_limit=10,
        per_device_eval_batch_size=args.eval_batchsize,
        predict_with_generate=True,
        generation_max_length=225,
        logging_steps=500,
        report_to=["tensorboard"],
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        optim="schedule_free_adamw",
    )

trainer = Seq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=raw_dataset["train"],
    eval_dataset=raw_dataset["eval"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    processing_class=processor.feature_extractor,
)

processor.save_pretrained(training_args.output_dir)

print("TRAINING IN PROGRESS...")
trainer.train(resume_from_checkpoint=args.resume_from_ckpt)
print("DONE TRAINING")
