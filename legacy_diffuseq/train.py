"""
Train a diffusion model on images.
"""
"""
This work is based off of the DiffuSeq implementation https://github.com/Shark-NLP/DiffuSeq
"""

import argparse
import json, torch, os
print("train cuda: ",torch.cuda.is_available())
print("train cuda: ",torch.cuda.device_count())

import numpy as np
from diffuseq.utils import dist_util, logger
from diffuseq.text_datasets import load_data_text
from diffuseq.step_sample import create_named_schedule_sampler
from basic_utils import (
    load_defaults_config,
    create_model_and_diffusion,
    args_to_dict,
    add_dict_to_argparser,
    load_model_emb,
    load_tokenizer
)
from train_util import TrainLoop
# from transformers import set_seed
import wandb
import os


os.environ["WANDB_MODE"] = "offline"

def create_argparser():
    defaults = dict()
    defaults.update(load_defaults_config())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults) # update latest args according to argparse
    return parser


def main():

    print("Entered train.py")

    args = create_argparser().parse_args()
    # set_seed(args.seed) 
    dist_util.setup_dist()
    logger.configure()
    logger.log("### Creating data loader...")

    tokenizer = load_tokenizer(args)
    model_weight, tokenizer = load_model_emb(args, tokenizer)

    data = load_data_text(
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        data_args = args,
        loaded_vocab=tokenizer,
        model_emb=model_weight # use model's weights as init
    )

    data_valid = load_data_text(
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        data_args=args,
        split='val',
        deterministic=True,
        loaded_vocab=tokenizer,
        model_emb=model_weight # using the same embedding wight with tranining data
    )

    print("The data got loaded successfully")

    print('#'*30, 'size of vocab', args.vocab_size)

    logger.log("### Creating model and diffusion...")
    
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, load_defaults_config().keys())
    )
    model.to(dist_util.dev())

    pytorch_total_params = sum(p.numel() for p in model.parameters())

    logger.log(f'### The parameter count is {pytorch_total_params}')
    schedule_sampler = create_named_schedule_sampler(args.schedule_sampler, diffusion)

    logger.log(f'### Saving the hyperparameters to {args.checkpoint_path}/training_args.json')
    with open(f'{args.checkpoint_path}/training_args.json', 'w') as f:
        json.dump(args.__dict__, f, indent=2)

    if ('LOCAL_RANK' not in os.environ) or (int(os.environ['LOCAL_RANK']) == 0):

        run_id_file = args.wandb_run_id_file
        run_id = None

        # Check if the run_id file exists and read the run_id
        if os.path.exists(run_id_file):
            with open(run_id_file, 'r') as file:
                run_id = file.read().strip()
                if not run_id:  # If the file is empty, reset run_id to None
                    run_id = None

        # Initialize wandb
        if run_id:
            # Resume the run with the existing run_id
            wandb.init(
                project=os.getenv("WANDB_PROJECT", "DiffuSeq"),
                name="Supek_pokretanje_alldata_promijenjeni_nll",
                group='DiffuSeq_VQA',
                id=run_id,
                resume="must" # only if continuing from checkpoint (upgrading existing project) 
            )
        else:
            # Start a new run and get the new run_id
            wandb.init(
                project=os.getenv("WANDB_PROJECT", "DiffuSeq"),
                name="Supek_pokretanje_alldata_promijenjeni_nll",
                group='DiffuSeq_VQA',
            )
            run_id = wandb.run.id
            # Write the new run_id to the file
            with open(run_id_file, 'w') as file:
                file.write(run_id)

        wandb.config.update(args.__dict__, allow_val_change=True)

    logger.log("### Training...")

    TrainLoop(
        model=model,
        diffusion=diffusion,
        data=data, ## train data
        batch_size=args.batch_size,
        microbatch=args.microbatch,
        lr=args.lr,
        ema_rate=args.ema_rate,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        resume_checkpoint=args.resume_checkpoint,
        use_fp16=args.use_fp16,
        fp16_scale_growth=args.fp16_scale_growth,
        schedule_sampler=schedule_sampler,
        weight_decay=args.weight_decay,
        learning_steps=args.learning_steps,
        checkpoint_path=args.checkpoint_path,
        gradient_clipping=args.gradient_clipping,
        eval_data=data_valid,  ## validation data
        eval_interval=args.eval_interval
    ).run_loop()

if __name__ == "__main__":
    main()
