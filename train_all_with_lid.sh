#!/bin/bash

# A/B-test companion to train_all.sh: same data and hyperparameters, but adds an
# auxiliary language-identification loss (see train/fine-tune_on_formosan_dialects_with_lid.py
# for what it does and why it's opt-in rather than the default).

WANDB_PROJECT="whisper-finetune-indigenous" torchrun --nproc_per_node=4 train/fine-tune_on_formosan_dialects_with_lid.py \
--model_name openai/whisper-large-v3 \
--language id \
--train_datasets formospeech/ntu_formosan_corpus formospeech/ilrdf_dicts formospeech/klokah formospeech/ithuan_formosan \
--eval_datasets formospeech/klokah formospeech/ithuan_formosan \
--sampling_rate 16000 \
--num_proc 16 \
--train_strategy epoch \
--learning_rate 7.5e-5 \
--warmup_ratio 0.1 \
--train_batchsize 100 \
--eval_batchsize 100 \
--gradient_accumulation_steps 1 \
--num_epochs 4 \
--lid_loss_weight 0.1 \
--output_dir outputs/schedule_free_7.5e-5_all_formosan_dialects_with_lid
