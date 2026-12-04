# Velundra postcards

Ten postcards from Velundra, a gothic cathedral city stuck in permanent twilight. It's the world of my anime series, *Pulled In*. I wanted to see if one model could keep the same look across ten different places.

Homework 1 for DataTalks.Club's [Production AI Agents for Generative Media](https://github.com/DataTalksClub/production-ai-agents-for-media-generation).

![All ten postcards](images/contact_sheet.jpg)

## The run

One Nebius Serverless AI Job: one startup, one model load, ten images.

| | |
|---|---|
| Model | [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) (Apache-2.0) |
| GPU | 1 × L40S, preemptible |
| Image size | 1344 × 896, 9 steps |
| Startup | 261 s |
| Model load, including the download | 543 s |
| Time per image (median of 10) | 5.25 s |
| Peak GPU memory | 22 GB |

## What an image costs

At about $0.80 an hour for the whole machine, the fixed cost per run is $0.179 and each image adds $0.0012.

| Images in one run | Cost per image |
|---|---|
| 10 | $0.019 |
| 100 | $0.0030 |
| 1,000 | **$0.0013** |

Almost all of a small run's cost is downloading the model, so keeping the weights on a disk would be the first thing to improve.

## Run it

```bash
nebius ai job create --name velundra-postcards \
  --image pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime \
  --platform gpu-l40s-a --preset 1gpu-16vcpu-64gb \
  --preemptible --follows-spot-price --timeout 1h --restart-policy never \
  --disk-size 100Gi --env OUT=/tmp/out \
  --inject-file generate.py:/app/generate.py \
  --inject-file requirements.txt:/app/requirements.txt \
  --container-command bash \
  --args "-c 'cd /app && pip install -q -r requirements.txt && python -u generate.py'"
```

The script prints the images to the job log as text (`PART` lines, base64), so there's no bucket to clean up. `unpack.py` turns a saved log back into images:

```bash
nebius ai job logs <job id> --tail 1000 > job.log
python unpack.py .
```

Delete the job when you have the images.
