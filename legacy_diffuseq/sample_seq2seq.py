"""
Generate a large batch of image samples from a model and save them as a large
numpy array. This can be used to produce samples for FID evaluation.
"""

import argparse
import os, json

import numpy as np
import torch as th
import torch.distributed as dist
from transformers import set_seed
from diffuseq.rounding import denoised_fn_round
from diffuseq.text_datasets import load_data_text

# from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

import time
from diffuseq.utils import dist_util, logger
from functools import partial
from basic_utils import (
    load_defaults_config,
    create_model_and_diffusion,
    add_dict_to_argparser,
    args_to_dict,
    load_tokenizer
)

def create_argparser():
    defaults = dict(model_path='legacy_diffuseq/diffuseq/checkpoint_models/ema_0.9999_280000.pt',
                    step=1000, # number of sampling steps; a value from 1 to diffusion_steps
                    out_dir='runs/legacy_sampling',
                    top_p=0)
    decode_defaults = dict(split='test', clamp_step=0, seed2=20, clip_denoised=False)
    defaults.update(load_defaults_config())
    defaults.update(decode_defaults)
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    parser.add_argument('image_question_index', type=int, help='The image question pair index for loading only part of the data')
    return parser


@th.no_grad()
def main():
    args = create_argparser().parse_args()

    dist_util.setup_dist()
    logger.configure()

    world_size = dist.get_world_size() or 1
    rank = dist.get_rank() or 0

    config_path = os.path.join(os.path.split(args.model_path)[0], "training_args.json")
    with open(config_path, 'rb', ) as f:
        training_args = json.load(f)
    training_args['batch_size'] = args.batch_size
    args.__dict__.update(training_args)

    logger.log("### Creating model and diffusion...")
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, load_defaults_config().keys())
    )

    model.load_state_dict(
        dist_util.load_state_dict(args.model_path, map_location="cpu")
    )

    pytorch_total_params = sum(p.numel() for p in model.parameters())
    logger.log(f'### The parameter count is {pytorch_total_params}')

    model.eval().requires_grad_(False).to(dist_util.dev())

    tokenizer = load_tokenizer(args)
    # dodavanje debug koraka
    # Assuming 'tokenizer' is your tokenizer instance and 'seq' is your list of token IDs
    # vocab_size = tokenizer.vocab_size
    # assert all(0 <= token_id < vocab_size for token_id in seq), "Token ID out of range."

    model_emb = th.nn.Embedding(
        num_embeddings=tokenizer.vocab_size, 
        embedding_dim=args.hidden_dim, 
        _weight=model.word_embedding.weight.clone().cpu()
    ).eval().requires_grad_(False)

    # Seed every stochastic reverse trajectory explicitly.  This makes repeated
    # DDIM/DDPM sweeps comparable and permits seed-level confidence intervals.
    set_seed(args.seed2)

    print("### Sampling...on", args.split)

    ## load data
    data_test = load_data_text(
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        deterministic=True,
        data_args=args,
        split=args.split,
        loaded_vocab=tokenizer,
        model_emb=model_emb.cpu(),  # using the same embedding wight with training data
        loop=False
    )

    start_t = time.time()

    # batch, cond = next(data_test)
    # print(batch.shape)

    model_base_name = os.path.basename(os.path.split(args.model_path)[0]) + f'.{os.path.split(args.model_path)[1]}'
    out_dir = args.out_dir #os.path.join(args.out_dir, f"{model_base_name.split('.ema')[0]}")
    if not os.path.isdir(out_dir):
        os.mkdir(out_dir)

    out_path = os.path.join(out_dir, f"ema{model_base_name.split('.ema')[1]}.samples")
    if not os.path.isdir(out_path):
        os.mkdir(out_path)
    out_path = os.path.join(out_path, f"seed{args.seed2}_clampstep{args.clamp_step}_step{args.step}_modelsteps{args.model_path[-9:-3]}.json")
    # fout = open(out_path, 'a')

    all_test_data = []

    idx = 0

    try:
        while True:
            batch, cond = next(data_test)
            # print(batch.shape)
            if idx % world_size == rank:  # Split data per nodes
                all_test_data.append(cond)
            idx += 1

    except StopIteration:

        print('### End of reading iteration...')

    model_emb.to(dist_util.dev())

    if idx % world_size and rank >= idx % world_size:
        all_test_data.append({})  # Dummy data for Remainder : for dist.barrier()

    if rank == 0:
        from tqdm import tqdm
        iterator = tqdm(all_test_data)
    else:
        iterator = iter(all_test_data)

    for cond in iterator:

        if not cond:  # Barrier for Remainder
            for i in range(world_size):
                dist.barrier()
            continue

        # take data from batch 'cond' and put them in embeddings
        input_ids_x = cond.pop('input_ids').to(dist_util.dev())  # take the tokens
        x_start = model.get_embeds(input_ids_x)  # embed the data

        input_ids_mask = cond.pop('input_mask')
        input_ids_mask_ori = input_ids_mask

        input_ids_x = (input_ids_mask.to(dist_util.dev()) * input_ids_x[:, :, 0]).to(int)  # leave only the answer

        input_filenames = cond.pop('input_file')

        # start from pure noise instead of the answer
        noise = th.randn_like(x_start)
        input_ids_mask = th.broadcast_to(input_ids_mask.unsqueeze(dim=-1), x_start.shape).to(dist_util.dev())
        x_noised = th.where(input_ids_mask == 0, x_start, noise)

        model_kwargs = {}

        if args.step == args.diffusion_steps:
            args.use_ddim = False
            step_gap = 1
        else:
            args.use_ddim = True
            step_gap = args.diffusion_steps//args.step

        sample_fn = (
            diffusion.p_sample_loop if not args.use_ddim else diffusion.ddim_sample_loop
        )

        sample_shape = (x_start.shape[0], args.seq_len, args.hidden_dim)

        samples = sample_fn(
            model,
            sample_shape,
            noise=x_noised,
            clip_denoised=args.clip_denoised,
            denoised_fn=partial(denoised_fn_round, args, model_emb),
            model_kwargs=model_kwargs,
            top_p=args.top_p,
            clamp_step=args.clamp_step,
            clamp_first=True,
            mask=input_ids_mask,
            x_start=x_start,
            gap=step_gap
        )

        sample = samples[-1]

        logits = model.get_logits(sample)  # bsz, seqlen, vocab  -100x64x28996  - predicting the answer
        cands = th.topk(logits, k=1, dim=-1)    # pick the best candidate for the answer

        word_lst_predicted = []
        word_lst_actual_ans = []
        word_lst_question = []

        for seq, input_mask in zip(cands.indices, input_ids_mask_ori):   #cands.indices.shape 100x64x1, input_ids_mask_ori 100x64
            len_x = args.seq_len - int(sum(input_mask).tolist())   #always 64-47 because the mask is only on the first 17 "tokens"
            word_lst_predicted.append(tokenizer.decode_token(seq[len_x:]))  # predicted, decoded answer

        for seq, input_mask, name in zip(input_ids_x, input_ids_mask_ori, input_filenames):
            len_x = args.seq_len - int(sum(input_mask).tolist())
            word_lst_question.append(name)  # original question and filename 
            word_lst_actual_ans.append(tokenizer.decode_token(seq[len_x:]))      # actual, decoded answer

        for i in range(world_size):
            if i == rank:  # Write files sequentially
                fout = open(out_path, 'a')
                for (recov, ref, src) in zip(word_lst_predicted, word_lst_actual_ans, word_lst_question):
                    print(json.dumps({"predicted_answer": recov, "actual_answer": ref, "question": src}), file=fout)
                fout.close()
            dist.barrier()
    print('### Total takes {:.2f}s .....'.format(time.time() - start_t))
    print(f'### Written the decoded output to {out_path}')


if __name__ == "__main__":
    main()
