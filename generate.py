"""Velundra postcards: 10 images in one run on one GPU, with the times that decide what an image costs.

One startup, one model load, ten images. Writes the images and metrics.json to OUT, then prints the images
to the log as text, so they can be collected without leaving any storage behind.
"""
import base64
import hashlib
import io
import json
import os
import statistics
import time

T0 = time.time()
import torch
from diffusers import ZImagePipeline

MODEL = "Tongyi-MAI/Z-Image-Turbo"      # Apache-2.0
W, H, STEPS, SEED = 1344, 896, 9, 7
OUT = os.environ.get("OUT", "out")

WORLD = ("Cinematic anime background painting, soft cel shading, rim light, subtle film grain, rich detail. Velundra, an empty gothic "
         "cathedral city of black stone in permanent twilight. Thin veins of glowing teal light run through the stone. The sky is two "
         "flat bands with a hard edge between them: deep violet above, blood orange near the horizon. No people, no text.")
SCENES = {
    "01_cathedral": "Wide low view up the steps of the great cathedral, two colossal spires against the sky, teal veins glowing up its front.",
    "02_bridge": "A long arched stone bridge lined with lanterns crosses a deep canyon of fog towards the city gates.",
    "03_rooftops": "Seen from a high balcony, a sea of steep black rooftops, chimneys and flying buttresses rolls away to the horizon.",
    "04_canal": "A narrow still canal between tall gothic houses, the orange and violet sky mirrored perfectly in the dark water.",
    "05_market": "An abandoned night market square, rows of empty stalls with dark red awnings, teal lanterns hanging on wires overhead.",
    "06_library": "Inside a vast ruined library, broken rose window, bookshelves ten storeys high, a shaft of orange light with floating dust.",
    "07_station": "An old railway station with a ribbed iron roof, a black steam train waiting at an empty wet platform.",
    "08_garden": "A walled cathedral garden of pale glowing white flowers and bare black trees, a cracked angel statue in the middle.",
    "09_clocktower": "Close to the giant glass face of a clock tower, its gears lit from behind, the tiny city far below.",
    "10_harbour": "A quiet stone harbour with black sailing ships, a lighthouse throwing one teal beam across the violet sea.",
}


def main():
    os.makedirs(OUT, exist_ok=True)
    t = time.time()
    pipe = ZImagePipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=False).to("cuda")
    load_s = time.time() - t
    print(f"model ready in {load_s:.1f} s (download included)", flush=True)

    times, images = {}, {}
    for name, scene in SCENES.items():
        torch.cuda.synchronize()
        t = time.time()
        img = pipe(prompt=f"{scene} {WORLD}", width=W, height=H, num_inference_steps=STEPS, guidance_scale=0.0,
                   generator=torch.Generator("cuda").manual_seed(SEED)).images[0]
        torch.cuda.synchronize()
        times[name] = round(time.time() - t, 2)
        images[name] = img
        print(f"{name} {times[name]} s", flush=True)

    metrics = {"model": MODEL, "gpu": torch.cuda.get_device_name(0), "size": f"{W}x{H}", "steps": STEPS, "seed": SEED,
               "script_started_unix": round(T0, 1), "load_s": round(load_s, 1), "gen_s": times,
               "gen_median_s": round(statistics.median(times.values()), 2),
               "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
    print("METRICS " + json.dumps(metrics), flush=True)
    json.dump(metrics, open(os.path.join(OUT, "metrics.json"), "w"), indent=1)

    for name, img in images.items():
        b = io.BytesIO()
        img.save(b, "WEBP", quality=90, method=4)
        raw = b.getvalue()
        open(os.path.join(OUT, name + ".webp"), "wb").write(raw)
        txt = base64.b64encode(raw).decode()
        n = 6000
        parts = [txt[i:i + n] for i in range(0, len(txt), n)]
        print(f"IMG {name} {len(parts)} {hashlib.sha256(raw).hexdigest()[:16]}", flush=True)
        for i, p in enumerate(parts):
            print(f"PART {name} {i} {p}", flush=True)
            time.sleep(0.004)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
