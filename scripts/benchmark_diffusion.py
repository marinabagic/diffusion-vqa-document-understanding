"""Train the DiffuSeq decoder with frozen CLIP or LayoutLMv3 features."""
import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

import torch
from tqdm.auto import tqdm
from datasets import load_from_disk
from transformers import AutoTokenizer, LayoutLMv3Processor, LayoutLMv3Model, set_seed
from train_layoutlmv3_docvqa import ocr_fields
from train_visual7w_baselines import encode_split
from transformers import CLIPModel, CLIPProcessor
from metrics import normalize_answer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "legacy_diffuseq"))
from basic_utils import create_model_and_diffusion, load_defaults_config
from diffuseq.rounding import denoised_fn_round


@torch.inference_mode()
def encode(dataset, name):
    if name == "visual7w":
        base = "openai/clip-vit-base-patch32"
        proc, enc = CLIPProcessor.from_pretrained(base), CLIPModel.from_pretrained(base).cuda().eval()
    else:
        base = "microsoft/layoutlmv3-base"
        proc = LayoutLMv3Processor.from_pretrained(base, apply_ocr=False)
        enc = LayoutLMv3Model.from_pretrained(base).cuda().eval()
    result = {}
    for split in (("train", "val", "test") if name == "visual7w" else ("train", "validation")):
        rows = dataset[split]
        if name == "visual7w":
            shared = Path("data/visual7w/clip_cache") / f"{split}.pt"
            r = torch.load(shared, map_location="cpu", weights_only=False) if shared.exists() else encode_split(rows, proc, enc, "cuda")
            result[split] = (torch.cat([r["image"], r["question"]], 1), r["ids"], [[a] for a in r["answers"]])
            continue
        feats, ids, answers = [], [], []
        for batch in tqdm(rows.iter(batch_size=8), total=(len(rows)+7)//8, desc=f"{name} {split} OCR features", mininterval=30):
            records = [dict(zip(batch, items)) for items in zip(*batch.values())]
            pairs = [ocr_fields(r) for r in records]
            inp = proc(images=[im.convert("RGB") for im in batch["image"]], text=batch["question"],
                       text_pair=[w for w,b in pairs], boxes=[b for w,b in pairs], padding="max_length",
                       truncation="only_second", max_length=512, return_tensors="pt").to("cuda")
            feats.append(enc(**inp).last_hidden_state[:, 0].cpu())
            ids.extend(batch["question_id"])
            answers.extend(batch["answers"])
        result[split] = torch.cat(feats), ids, answers
    return result


def main(name, smoke=False, *, seeds=(13, 29, 47), epochs=12, train_limit=None,
         eval_limit=None, sampling_steps=(50, 100, 250, 500, 1000, 2000),
         run_tag="", sweep_limit=None):
    root = Path("runs") / ("diffusion_" + name + ("_" + run_tag if run_tag else ""))
    root.mkdir(exist_ok=True, parents=True)
    settings = dict(dataset=name, seeds=list(seeds), epochs=epochs, train_limit=train_limit,
                    eval_limit=eval_limit, sampling_steps=list(sampling_steps),
                    sweep_limit=sweep_limit, run_tag=run_tag)
    settings_file = root / "run_config.json"
    if settings_file.exists() and json.loads(settings_file.read_text()) != settings:
        raise ValueError(f"Configuration changed in {root}; choose another --run-tag")
    settings_file.write_text(json.dumps(settings, indent=2))
    cache = root / "features.pt"
    if not cache.exists():
        features = encode(load_from_disk("data/" + name), name)
        torch.save(features, cache.with_suffix(".tmp"))
        cache.with_suffix(".tmp").replace(cache)
    data = torch.load(cache, weights_only=False)
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    config = dict(load_defaults_config(), vocab_size=len(tok))
    for seed in ((13,) if smoke else seeds):
        set_seed(seed)
        model, diffusion = create_model_and_diffusion(**config)
        model.cuda()
        width = data["train"][0].shape[1]
        adapter = (torch.nn.Linear(width, 1024) if width != 1024 else torch.nn.Identity()).cuda()
        optimizer = torch.optim.AdamW([*model.parameters(), *adapter.parameters()], lr=1e-4)
        def pack(features, tokens):
            prefix = adapter(features.cuda()).reshape(-1,16,64)
            sep = prefix.new_full((len(prefix),1,64),tok.sep_token_id)
            return torch.cat([prefix,sep,tokens.cuda()[:,:,None].expand(-1,-1,64)],1)
        features, ids, refs = data["train"]
        if train_limit is not None and train_limit < len(ids):
            generator = torch.Generator().manual_seed(seed)
            selected = torch.randperm(len(ids), generator=generator)[:train_limit]
            features = features[selected]
            refs = [refs[i] for i in selected.tolist()]
            ids = [ids[i] for i in selected.tolist()]
        tokens = tok([a[0] for a in refs], truncation=True, max_length=47, padding="max_length", return_tensors="pt").input_ids
        best = root / f"seed{seed}.pt"
        last = root / f"seed{seed}_last.pt"
        first_epoch, best_loss = 0, float("inf")
        if last.exists():
            saved = torch.load(last, map_location="cpu", weights_only=False)
            model.load_state_dict(saved["model"])
            adapter.load_state_dict(saved["adapter"])
            optimizer.load_state_dict(saved["optimizer"])
            first_epoch, best_loss = saved["epoch"], saved["best_loss"]
            print(f"{name} seed {seed}: resuming at epoch {first_epoch+1}/{epochs}", flush=True)
        if first_epoch < (1 if smoke else epochs):
            for epoch in range(first_epoch, 1 if smoke else epochs):
                model.train()
                for ix in tqdm(torch.randperm(len(ids)).split(24), desc=f"{name} seed {seed} epoch {epoch+1}/{epochs} train", mininterval=30):
                    x = pack(features[ix],tokens[ix])
                    mask = torch.zeros(x.shape[:2], device="cuda")
                    mask[:,17:] = 1
                    t = torch.randint(2000,(len(ix),),device="cuda")
                    loss = diffusion.training_losses(model,None,t,model_kwargs=dict(input_ids=x,input_mask=mask))["loss"].mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'{name} non-finite diffusion loss')
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                model.eval()
                val, _, answers = data.get("val",data.get("validation"))
                with torch.no_grad(), torch.random.fork_rng(devices=[0]):
                    torch.manual_seed(101)
                    total = 0.
                    for offset in tqdm(range(0,len(val),24), desc=f"{name} seed {seed} epoch {epoch+1}/{epochs} validation", mininterval=30):
                        a = answers[offset:offset+24]
                        y = tok([v[0] for v in a], truncation=True,max_length=47,padding="max_length",return_tensors="pt").input_ids
                        x = pack(val[offset:offset+24], y)
                        mask = torch.zeros(x.shape[:2],device="cuda")
                        mask[:,17:] = 1
                        t = torch.randint(2000,(len(x),),device="cuda")
                        total += diffusion.training_losses(model,None,t,model_kwargs=dict(input_ids=x,input_mask=mask))["loss"].sum().item()
                    if total < best_loss:
                        best_loss = total
                        torch.save((model.state_dict(),adapter.state_dict(),epoch,best_loss/len(val)),best.with_suffix(".tmp"))
                        best.with_suffix(".tmp").replace(best)
                    torch.save(dict(model=model.state_dict(), adapter=adapter.state_dict(),
                                    optimizer=optimizer.state_dict(), epoch=epoch+1,
                                    best_loss=best_loss), last.with_suffix(".tmp"))
                    last.with_suffix(".tmp").replace(last)
                    print(f"{name} seed {seed}: epoch {epoch+1}/{epochs}, validation loss {total/len(val):.5f}, best {best_loss/len(val):.5f}", flush=True)
        state, projection, _, _ = torch.load(best, map_location="cpu", weights_only=False)
        model.load_state_dict(state)
        adapter.load_state_dict(projection)
        model.eval()
        split = "test" if name == "visual7w" else "validation"
        feats, ids_eval, refs_eval = data[split]
        plans = [(3, None)] if smoke else [(steps, eval_limit) for steps in sampling_steps]
        if not smoke and sweep_limit:
            plans += [(steps, sweep_limit) for steps in (50, 100, 250, 500, 1000, 2000)
                      if (steps, sweep_limit) not in plans]
        for steps, limit in plans:
            n_eval = min(len(feats), limit) if limit else len(feats)
            if n_eval < len(feats):
                selected_eval = torch.randperm(len(feats), generator=torch.Generator().manual_seed(2026))[:n_eval].sort().values.tolist()
            else:
                selected_eval = list(range(len(feats)))
            suffix = f"_n{n_eval}" if n_eval < len(feats) else ""
            output = root / f"{split}_seed{seed}_steps{steps}{suffix}_predictions.jsonl"
            if output.exists():
                continue
            print(f"{name} seed {seed}: decoding {n_eval} {split} examples with {steps} steps", flush=True)
            set_seed(seed)
            schedule = create_model_and_diffusion(**dict(config,timestep_respacing=str(steps)))[1] if steps != 2000 else diffusion
            sampler = schedule.ddim_sample_loop_progressive if steps != 2000 else schedule.p_sample_loop_progressive
            options = {} if steps != 2000 else dict(clamp_step=0,clamp_first=True,top_p=0)
            with torch.inference_mode(), output.with_suffix(".tmp").open("w") as stream:
                for i in tqdm(range(0,n_eval,16), desc=f"{name} seed {seed} budget {steps} decoding", mininterval=30):
                    batch_ids = selected_eval[i:min(i+16,n_eval)]
                    f = feats[batch_ids]
                    x = model.get_embeds(pack(f, torch.zeros(len(f),47,dtype=torch.long)))
                    mask = torch.zeros_like(x)
                    mask[:,17:] = 1
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    for sample in sampler(model,x.shape,noise=torch.where(mask.bool(),torch.randn_like(x),x),mask=mask,x_start=x,clip_denoised=False,denoised_fn=partial(denoised_fn_round,None,model.word_embedding),**options):
                        pass
                    preds = tok.batch_decode(model.get_logits(sample["sample"][:,17:]).argmax(-1).cpu(),skip_special_tokens=True)
                    ms = (time.perf_counter()-start)*1000/len(f)
                    for j,pred in enumerate(preds,i):
                        index = selected_eval[j]
                        stream.write(json.dumps(dict(id=ids_eval[index],prediction=pred,answers=refs_eval[index],seed=seed,model=name+"_DiffuSeq",sampling_steps=steps,latency_ms=ms))+"\n")
            output.with_suffix(".tmp").replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["docvqa", "visual7w"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[13, 29, 47])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument("--sampling-steps", type=int, nargs="+", default=[50, 100, 250, 500, 1000, 2000])
    parser.add_argument("--sweep-limit", type=int)
    parser.add_argument("--run-tag", default="")
    args = parser.parse_args()
    main(args.dataset, args.smoke, seeds=args.seeds, epochs=args.epochs,
         train_limit=args.train_limit, eval_limit=args.eval_limit,
         sampling_steps=args.sampling_steps, sweep_limit=args.sweep_limit,
         run_tag=args.run_tag)
