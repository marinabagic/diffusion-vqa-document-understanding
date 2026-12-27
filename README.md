# Diffusion-Based Sequence Generation for Visual Question Answering

Research code and aggregate experiment summaries accompanying the paper *Diffusion-Based Sequence Generation for Visual Question Answering: Towards Multimodal Document Understanding*.

## Layout

- `original_implementation/` contains the Visual7W CLIP feature extraction, DiffuSeq adaptation and original evaluation scripts. Cluster-specific absolute paths were replaced with relative paths. Its original PBS and container jobs, data, photographs and checkpoint files are omitted.
- `legacy_diffuseq/` contains the diffusion implementation used by the experiment runner.
- `scripts/` contains dataset preparation, matched baselines, DocVQA conditioning, Qwen2.5-VL direct inference and scoring.
- `results/` contains aggregate JSON metrics and experiment settings, copied from the completed runs. It contains no question-level data.

## Reproduction

Use Linux with two CUDA GPUs for the full targeted run. The experiments were conducted on two A100 40 GB GPUs. Python 3.11 is recommended. Create your own environment outside this repository, install a compatible PyTorch CUDA build, then install `requirements.txt` and `blobfile`. The historical scripts in `original_implementation` were developed in an older environment. The current targeted runner uses `legacy_diffuseq` and `scripts`.

Place locally obtained Visual7W and DocVQA datasets under `data/visual7w` and `data/docvqa` in the formats produced by the preparation scripts. Consult each dataset's own access and licensing terms. A preparation path is:

```bash
python scripts/download_datasets.py --dataset docvqa --output data/docvqa
python scripts/prepare_visual7w.py --help
bash run_targeted.sh start
bash run_targeted.sh status
```

The full run trains diffusion and baseline models. Qwen2.5-VL uses a separately downloaded Hugging Face model and can be run on physical GPU 1 after the other GPU 1 stages finish:

```bash
bash run_qwen_direct.sh start
bash run_qwen_direct.sh status
```

The shell runner requires an activated environment with `VIRTUAL_ENV` set. Long runs write checkpoints, predictions and logs under ignored `runs/`. For a quick syntax check, use `python -m compileall -q scripts legacy_diffuseq original_implementation`.

## Interpretation

Visual7W Telling uses 1,024 matched test questions for the three-way comparison. DocVQA uses all 5,349 labelled validation questions and three diffusion seeds. `results/` records exact match, ANLS, rescaled BERTScore and candidate-ranking summaries. The Visual7W candidate ranking compares generated answers with four choices by CLIP text cosine. Ties favour the first choice in the stored candidate order, which can bias the reported accuracy. The DocVQA diffusion results are near zero and should be reported alongside the stronger baselines.

## Provenance and third-party code

The diffusion implementation derives from DiffuSeq. CLIP, LayoutLMv3, Visual7W, DocVQA and Qwen2.5-VL are third-party resources. Cite their original publications and review their licenses before distributing derivative code or models. This repository distributes source and aggregate metrics only. No pretrained weights, dataset images, credentials or model tokens are included.
