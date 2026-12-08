#!/bin/bash

WANDB_PROJECT="whisper-finetune-indigenous" uv run torchrun --nproc_per_node=4 train/fine-tune_on_formosan_dialects.py \
--model_name ILRDF/whisper-large-v2-formosan-all \
--language id \
--train_datasets formospeech/ntu_formosan_corpus formospeech/ilrdf_dicts formospeech/klokah formospeech/ithuan_formosan \
--eval_datasets formospeech/klokah formospeech/ithuan_formosan \
--sampling_rate 16000 \
--num_proc 48 \
--train_strategy epoch \
--learning_rate 1e-4 \
--warmup_ratio 0.1 \
--train_batchsize 2 \
--eval_batchsize 16 \
--gradient_accumulation_steps 64 \
--num_epochs 1 \
--output_dir outputs/ilrdf_init_1e-4_all_formosan_dialects
