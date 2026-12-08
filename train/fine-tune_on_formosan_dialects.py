import argparse
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List

from datetime import timedelta

from accelerate import PartialState

# Interleaving training (small batches, long-lived) with eval generate() (larger
# batches, growing KV-cache allocations of many different sizes) fragments the CUDA
# caching allocator badly enough to OOM even when the raw byte total would fit -
# expandable_segments lets the allocator grow/shrink one segment instead of hoarding
# many differently-sized blocks. Must be set before the first CUDA context/allocation.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch

# datasets.Dataset.map(num_proc>1) forks worker processes; if torch has already
# spun up its OpenMP thread pool beforehand (e.g. from a prior tensor op), those
# forked workers can deadlock at 0% forever. Capping to 1 thread before anything
# else runs avoids that - this only affects CPU-side ops, not the GPU training loop.
torch.set_num_threads(1)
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
)

import evaluate
from whisper_finetune_formosan.lang_codes import FORMOSAN_LANG_CODES, SORTED_LANG_CODES

#######################     ARGUMENT PARSING        #########################

parser = argparse.ArgumentParser(
    description="Fine-tuning script for Whisper models on the Formosan indigenous "
    "language/dialect datasets (formospeech/ntu_formosan_corpus, formospeech/ilrdf_dicts, "
    "formospeech/klokah, formospeech/ithuan_formosan). Every config of every dataset is "
    "loaded automatically. A real Whisper-style language token (e.g. `<|ami-x-frng|>`) is "
    "added to the tokenizer for each of the 42 dialects, replacing the usual `<|lang|>` "
    "slot in the decoder sequence - the same mechanism Whisper itself uses for its "
    "original 99 languages, just extended to ones it was never trained on."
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
    help="Placeholder Whisper language used only to build a valid prefix-token template "
    "(to read off the <|startoftranscript|>/<|transcribe|>/<|notimestamps|> token ids - "
    "any valid Whisper language works here, it doesn't have to be related to Formosan "
    "languages). The <|lang|> slot itself is discarded and replaced per-example with the "
    "dialect's own added language token, so this does not identify the dialect being "
    "transcribed.",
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
    "--logging_steps",
    type=int,
    required=False,
    default=500,
    help="How often (in steps) to log training loss - lower this for short probe runs "
    "(e.g. an LR sweep with --train_strategy steps --num_steps a few hundred) where "
    "the default wouldn't log anything before the run ends.",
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
    "'eval' split is loaded and concatenated. (ntu_formosan_corpus and ilrdf_dicts only "
    "ship a 'train' split, so they are not valid choices here.)",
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


#############################       MODEL LOADING       #####################################

feature_extractor = WhisperFeatureExtractor.from_pretrained(args.model_name)
processor = WhisperProcessor.from_pretrained(
    args.model_name, language=args.language, task="transcribe"
)

model = WhisperForConditionalGeneration.from_pretrained(
    args.model_name,
    attn_implementation="sdpa",
    # Without this, from_pretrained loads fp32 weights regardless of the bf16=True
    # below (that only controls autocast during forward/backward) - for a 1.5B+
    # parameter model, fp32 weights + fp32 grad + fp32 AdamW momentum/variance is
    # ~4x the parameter count in GB, which doesn't fit in 24GB of VRAM. Loading the
    # weights themselves as bf16 roughly halves that static memory footprint.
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

# Add one real Whisper-style language token per Formosan dialect (e.g. <|ami-x-frng|>),
# the same mechanism Whisper itself uses for its 99 original languages. TRANSCRIBE/
# NOTIMESTAMPS_TOKEN_ID come from the placeholder --language's prefix_tokens template -
# they're the same for every language, only the <|lang|> slot (prefix_tokens[1]) varies,
# and that slot gets replaced per-example below with the dialect's own token instead.
# prefix_tokens[0] (<|startoftranscript|>, i.e. decoder_start_token_id) is deliberately
# NOT included in the labels built below: the model's forward pass already prepends
# decoder_start_token_id on its own when it builds decoder_input_ids from labels, so
# repeating it as the first label would just waste a token position on predicting a
# constant. (The data collator has an "if labels start with bos_token_id, strip it" guard
# for exactly this situation, but Whisper's tokenizer.bos_token_id is <|endoftext|>, not
# <|startoftranscript|>, so that guard never actually fires - simplest to just not add it.)
DECODER_START_TOKEN_ID, PLACEHOLDER_LANG_TOKEN_ID, TRANSCRIBE_TOKEN_ID, NOTIMESTAMPS_TOKEN_ID = (
    processor.tokenizer.prefix_tokens
)
assert DECODER_START_TOKEN_ID == model.config.decoder_start_token_id
placeholder_lang_embedding = (
    model.get_input_embeddings().weight.data[PLACEHOLDER_LANG_TOKEN_ID].clone()
)

processor.tokenizer.add_special_tokens(
    {"additional_special_tokens": [f"<|{code}|>" for code in SORTED_LANG_CODES]}
)
model.resize_token_embeddings(len(processor.tokenizer))
LANG_CODE_TO_TOKEN_ID = {
    code: processor.tokenizer.convert_tokens_to_ids(f"<|{code}|>")
    for code in SORTED_LANG_CODES
}

# resize_token_embeddings() initializes new rows from a statistical fit (mean/covariance)
# of the existing embedding table by default - a reasonable generic default, but blind to
# any actual phonetic/typological information. Per Whisper maintainer guidance
# (https://github.com/openai/whisper/discussions/13), fine-tuning on a new language
# transfers better when starting from a linguistically related *existing* language token
# than from scratch - --language defaults to "id" (Indonesian), an Austronesian language
# like the Formosan ones, so its pretrained embedding is a more informed starting point
# for all 42 new dialect tokens than the statistical default. Whisper ties the input and
# output (LM head) embeddings, so writing the input embedding table is sufficient - no
# separate write to get_output_embeddings() is needed.
assert model.config.tie_word_embeddings
with torch.no_grad():
    for token_id in LANG_CODE_TO_TOKEN_ID.values():
        model.get_input_embeddings().weight.data[token_id] = placeholder_lang_embedding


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
                # Not every dataset ships every split (e.g. ntu_formosan_corpus and
                # ilrdf_dicts only have a 'train' split, no 'eval').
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


max_label_length = model.config.max_target_positions
min_input_length = 0.0
max_input_length = 30.0


def is_in_length_range(audio, sentence):
    # Deliberately cheap: no feature extraction, no full tokenization with special
    # tokens - just enough to filter out unusable examples. The real log-Mel features
    # and labels (lang_code token + transcribe + notimestamps + text) are computed per
    # batch in the data collator below instead of up front over the whole dataset here.
    input_length = len(audio["array"]) / audio["sampling_rate"]
    # +4 accounts for the lang_code/transcribe/notimestamps tokens the collator prepends
    # plus the eos token it appends
    label_length = len(processor.tokenizer.tokenize(sentence)) + 4
    return (
        min_input_length < input_length < max_input_length
        and 0 < label_length < max_label_length
    )


print("DATASET PREPARATION IN PROGRESS...")
raw_dataset = DatasetDict()

# torchrun --nproc_per_node=N starts N independent copies of this whole script (one per
# GPU rank), so without this guard every rank would redundantly re-run the entire dataset
# load + .filter() pipeline in parallel - up to N * args.num_proc worker processes all
# competing for the same CPU/disk at once. Letting only the main process (local rank 0)
# do the work first means it alone builds the on-disk Arrow cache; every other rank then
# hits that same cache via datasets' fingerprinting and skips straight to reading the
# result instead of recomputing it.
with PartialState(timeout=timedelta(hours=4)).main_process_first():
    raw_dataset["train"] = load_all_configs(args.train_datasets, "train")
    raw_dataset["eval"] = load_all_configs(args.eval_datasets, "eval")

    raw_dataset = raw_dataset.filter(
        is_in_length_range,
        input_columns=["audio", "sentence"],
        num_proc=args.num_proc,
    )

###############################     DATA COLLATOR AND METRIC DEFINITION     ########################


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    # feature_extractor always returns float32; the model's forward pass during training
    # is protected by autocast (bf16=True below) so a dtype mismatch there is silently
    # cast away, but Seq2SeqTrainer's eval calls model.generate() with no autocast at
    # all, so a bf16-loaded model crashes on float32 input_features unless we cast
    # explicitly here.
    input_features_dtype: torch.dtype = torch.float32
    # At eval time the trainer's generate() call has no way to know which dialect
    # each row belongs to - left unforced it has to guess the <|lang_code|> token
    # itself, and early in training it guesses badly, producing near-garbage
    # transcripts and an inflated/meaningless WER. Precomputing each row's own
    # 3-token prefix here lets DialectForcedSeq2SeqTrainer.prediction_step force it
    # via decoder_input_ids, so eval WER reflects real transcription quality given
    # the correct dialect, matching how evaluate_on_formosan_dialects.py does it.
    is_eval: bool = False

    def __call__(
        self, features: List[Dict[str, Any]]
    ) -> Dict[str, torch.Tensor]:
        # Log-Mel features and labels are computed here, per batch, rather than once up
        # front over the whole dataset (see is_in_length_range above) - this is the part
        # that actually costs CPU time, and doing it here lets it run inside the
        # dataloader workers (dataloader_num_workers) overlapped with GPU compute,
        # instead of as one big serial pass that has to finish before training can start.
        audios = [feature["audio"] for feature in features]
        arrays = [audio["array"] for audio in audios]
        sampling_rate = audios[0]["sampling_rate"]
        batch = self.processor.feature_extractor(
            arrays, sampling_rate=sampling_rate, return_tensors="pt"
        )
        batch["input_features"] = batch["input_features"].to(self.input_features_dtype)

        # encode target text to label ids, with the dialect's own language token
        # standing in for the usual <|lang|> slot: <|startoftranscript|> <|lang_code|>
        # <|transcribe|> <|notimestamps|> ...text... (<|startoftranscript|> itself is
        # not included - see the long comment where LANG_CODE_TO_TOKEN_ID is built.)
        label_features = []
        for feature in features:
            text_ids = self.processor.tokenizer(
                feature["sentence"], add_special_tokens=False
            ).input_ids
            lang_token_id = LANG_CODE_TO_TOKEN_ID[feature["lang_code"]]
            # add_special_tokens=False above means text_ids has no eos of its own - without
            # explicitly appending one here, the model is never taught where a transcript
            # ends, and free-running generation at eval time never stops until it hits
            # generation_max_length, producing degenerate repeated output and wildly
            # inflated WER. tokenizer.pad() below still pads correctly afterwards since
            # its attention_mask is built from each row's real (pre-pad) length, not from
            # matching eos_token_id (which equals pad_token_id for Whisper's tokenizer).
            label_features.append(
                {
                    "input_ids": [lang_token_id, TRANSCRIBE_TOKEN_ID, NOTIMESTAMPS_TOKEN_ID]
                    + text_ids
                    + [self.processor.tokenizer.eos_token_id]
                }
            )

        # pad the labels to max length
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # replace padding with -100 to ignore loss correctly
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        if self.is_eval:
            # Passing decoder_input_ids to generate() is taken completely verbatim for
            # Whisper (see transformers/models/whisper/generation_whisper.py's
            # _prepare_decoder_input_ids: "if decoder_input_ids in kwargs: return it
            # as-is") - unlike the base GenerationMixin, it does NOT auto-prepend
            # decoder_start_token_id. Training's decoder_input_ids (built by
            # shift_tokens_right from labels) always starts with it, so omitting it here
            # would feed the model a sequence it never saw starting this way in training.
            batch["forced_prefix_ids"] = torch.tensor(
                [
                    [
                        DECODER_START_TOKEN_ID,
                        LANG_CODE_TO_TOKEN_ID[feature["lang_code"]],
                        TRANSCRIBE_TOKEN_ID,
                        NOTIMESTAMPS_TOKEN_ID,
                    ]
                    for feature in features
                ],
                dtype=torch.long,
            )

        batch["labels"] = labels

        return batch


data_collator = DataCollatorSpeechSeq2SeqWithPadding(
    processor=processor, input_features_dtype=model.dtype
)
eval_data_collator = DataCollatorSpeechSeq2SeqWithPadding(
    processor=processor, input_features_dtype=model.dtype, is_eval=True
)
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
        logging_steps=args.logging_steps,
        report_to=["wandb"],
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        optim="adamw_torch",
        dataloader_num_workers=16,
        max_grad_norm=1.0,
        # The dataset still carries raw "audio"/"sentence"/"lang_code" columns (the data
        # collator needs them to compute features/labels per batch) - none of those are
        # WhisperForConditionalGeneration.forward() arguments, so the default
        # remove_unused_columns=True would strip them before the collator ever sees them.
        remove_unused_columns=False,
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
        logging_steps=args.logging_steps,
        report_to=["wandb"],
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        optim="adamw_torch",
        dataloader_num_workers=16,
        # See the matching comment in the "epoch" branch above.
        remove_unused_columns=False,
    )

class DialectForcedSeq2SeqTrainer(Seq2SeqTrainer):
    """Seq2SeqTrainer that forces each eval row's own dialect token as the
    generation prefix (via eval_data_collator's forced_prefix_ids), instead of
    letting generate() guess the dialect - see the comment on
    DataCollatorSpeechSeq2SeqWithPadding.is_eval for why that guess is unreliable
    early in training and inflates WER.
    """

    def __init__(self, *args, eval_data_collator=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.eval_data_collator = eval_data_collator

    def get_eval_dataloader(self, eval_dataset=None):
        if self.eval_data_collator is None:
            return super().get_eval_dataloader(eval_dataset)
        original_collator = self.data_collator
        self.data_collator = self.eval_data_collator
        try:
            return super().get_eval_dataloader(eval_dataset)
        finally:
            self.data_collator = original_collator

    def evaluate(self, *args, **kwargs):
        metrics = super().evaluate(*args, **kwargs)
        # Eval's generate() allocates large, varying-size KV-cache blocks that
        # fragment the caching allocator relative to training's small, steady
        # allocations - freeing the cache back after eval avoids that fragmentation
        # snowballing into an OOM a few training steps later.
        torch.cuda.empty_cache()
        return metrics

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None, **gen_kwargs):
        if not self.args.predict_with_generate or prediction_loss_only:
            return super().prediction_step(
                model, inputs, prediction_loss_only, ignore_keys=ignore_keys
            )

        has_labels = "labels" in inputs
        inputs = self._prepare_inputs(inputs)
        forced_prefix_ids = inputs.pop("forced_prefix_ids")

        if len(gen_kwargs) == 0 and hasattr(self, "_gen_kwargs"):
            gen_kwargs = self._gen_kwargs.copy()
        if gen_kwargs.get("num_beams") is None:
            gen_kwargs.pop("num_beams", None)
        if gen_kwargs.get("max_length") is None:
            gen_kwargs.pop("max_length", None)

        generation_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        generated_tokens = self.model.generate(
            **generation_inputs, decoder_input_ids=forced_prefix_ids, **gen_kwargs
        )

        gen_config = self.model.generation_config
        if generated_tokens.shape[-1] < gen_config.max_length:
            generated_tokens = self._pad_tensors_to_max_len(generated_tokens, gen_config.max_length)

        with torch.no_grad():
            if has_labels:
                with self.compute_loss_context_manager():
                    # `inputs` no longer has forced_prefix_ids at this point, so this
                    # takes the normal shift-labels-right teacher-forcing path, giving
                    # a loss directly comparable to training loss.
                    outputs = model(**inputs)
                loss = (outputs["loss"] if isinstance(outputs, dict) else outputs[0]).detach().mean()
            else:
                loss = None

        if self.args.prediction_loss_only:
            return loss, None, None

        labels = inputs["labels"] if has_labels else None
        if has_labels and labels.shape[-1] < gen_config.max_length:
            labels = self._pad_tensors_to_max_len(labels, gen_config.max_length)

        return loss, generated_tokens, labels


trainer = DialectForcedSeq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=raw_dataset["train"],
    eval_dataset=raw_dataset["eval"],
    data_collator=data_collator,
    eval_data_collator=eval_data_collator,
    compute_metrics=compute_metrics,
    processing_class=processor.feature_extractor,
)

processor.save_pretrained(training_args.output_dir)
with open(
    os.path.join(training_args.output_dir, "lang_code_to_token_id.json"), "w"
) as f:
    json.dump(LANG_CODE_TO_TOKEN_ID, f, ensure_ascii=False, indent=2)

print("TRAINING IN PROGRESS...")
trainer.train(resume_from_checkpoint=args.resume_from_ckpt)
print("DONE TRAINING")
