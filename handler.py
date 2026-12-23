"""
RunPod Serverless handler: Text -> Image (Shuttle-3 / FLUX) -> 3D PBR GLB (Hunyuan3D-2.1).

Memory-safe stage-by-stage execution:
Each pipeline (T2I -> RemBG -> Hunyuan3D Shape -> Hunyuan3D PBR Paint) is explicitly unloaded
from GPU VRAM and host System RAM before loading the next stage, keeping peak RAM well below
RunPod's 46 GiB container limit and working cleanly on both A40 (48 GB) and RTX 4090 (24 GB).
"""
import base64
import gc
import io
import os
import re
import sys
import tempfile
import time
import uuid
from pathlib import Path

# Point HuggingFace cache to RunPod Network Volume if mounted
if os.path.isdir("/runpod-volume"):
    CACHE_ROOT = "/runpod-volume/hf_cache"
else:
    CACHE_ROOT = "/tmp/hf_cache"
os.makedirs(CACHE_ROOT, exist_ok=True)
os.environ.setdefault("HF_HOME", CACHE_ROOT)
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", CACHE_ROOT)
os.environ.setdefault("TORCH_HOME", os.path.join(CACHE_ROOT, "torch"))

APP_DIR = "/app/Hunyuan3D-2.1"
sys.path.insert(0, APP_DIR)
sys.path.insert(0, os.path.join(APP_DIR, "hy3dshape"))
sys.path.insert(0, os.path.join(APP_DIR, "hy3dpaint"))

import requests
import runpod
import torch
import trimesh
from PIL import Image

try:
    from torchvision_fix import apply_fix
    apply_fix()
except Exception as e:
    print(f"[init] torchvision_fix skipped: {e}", flush=True)

from hy3dshape.rembg import BackgroundRemover
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig


def free_memory(*objs):
    for obj in objs:
        try:
            if hasattr(obj, "to"):
                obj.to("cpu")
        except Exception:
            pass
    del objs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def generate_reference_image(prompt: str, seed: int | None = None) -> Image.Image:
    from diffusers import AutoPipelineForText2Image

    model_id = os.environ.get("T2I_MODEL", "shuttleai/shuttle-3-diffusion")
    studio_prompt = (
        f"3D game asset studio render of {prompt}, single isolated object centered, "
        "full body visible, clean solid white background, soft neutral studio lighting, "
        "three-quarter front view, sharp details, no shadows on background, no text"
    )
    print(f"[t2i] Loading {model_id}...", flush=True)
    pipe = AutoPipelineForText2Image.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    # Place directly on GPU if VRAM >= 36 GB (A40 48GB), else sequential offload
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0
    )
    if vram_gb >= 36:
        pipe.to("cuda")
    else:
        pipe.enable_sequential_cpu_offload()

    gen = torch.Generator("cpu").manual_seed(seed) if seed is not None else None
    kwargs = {
        "prompt": studio_prompt,
        "guidance_scale": 0.0,
        "num_inference_steps": 4,
        "height": 1024,
        "width": 1024,
        "generator": gen,
    }
    if "flux" in model_id.lower() or "shuttle" in model_id.lower():
        kwargs["max_sequence_length"] = 256

    print("[t2i] Generating reference image...", flush=True)
    img = pipe(**kwargs).images[0]

    # Completely release T2I model from GPU and host System RAM before loading Hunyuan3D
    del pipe
    free_memory()
    print("[t2i] Done and unloaded.", flush=True)
    return img


def load_input_image(job_input: dict) -> tuple[Image.Image, str]:
    if job_input.get("image_base64"):
        raw = base64.b64decode(job_input["image_base64"])
        return Image.open(io.BytesIO(raw)), "image_base64"
    if job_input.get("image_url"):
        resp = requests.get(job_input["image_url"], timeout=60)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)), "image_url"
    if job_input.get("prompt"):
        img = generate_reference_image(job_input["prompt"], job_input.get("seed"))
        return img, "prompt"
    raise ValueError("Provide one of: 'prompt', 'image_url', or 'image_base64'.")


def maybe_upload_b2(glb_path: str, ref_png_path: str, slug: str) -> dict | None:
    bucket = os.environ.get("B2_BUCKET")
    endpoint = os.environ.get("B2_ENDPOINT")
    key_id = os.environ.get("B2_KEY_ID")
    app_key = os.environ.get("B2_APP_KEY")
    if not all([bucket, endpoint, key_id, app_key]):
        return None

    import boto3
    from botocore.config import Config

    region = endpoint.split(".")[1] if "." in endpoint else "us-east-005"
    s3 = boto3.client(
        "s3",
        endpoint_url=f"https://{endpoint}",
        region_name=region,
        aws_access_key_id=key_id,
        aws_secret_access_key=app_key,
        config=Config(
            signature_version="s3v4",
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )
    prefix = os.environ.get("B2_OUTPUT_PREFIX", "generated_3d").strip("/")
    uid = uuid.uuid4().hex[:8]
    glb_key = f"{prefix}/{slug}_{uid}/{slug}.glb"
    png_key = f"{prefix}/{slug}_{uid}/preview.png"

    s3.upload_file(glb_path, bucket, glb_key, ExtraArgs={"ContentType": "model/gltf-binary"})
    s3.upload_file(ref_png_path, bucket, png_key, ExtraArgs={"ContentType": "image/png"})

    glb_url = s3.generate_presigned_url(
        "get_object", Params={"Bucket": bucket, "Key": glb_key}, ExpiresIn=86400
    )
    png_url = s3.generate_presigned_url(
        "get_object", Params={"Bucket": bucket, "Key": png_key}, ExpiresIn=86400
    )
    return {
        "b2_bucket": bucket,
        "glb_key": glb_key,
        "preview_key": png_key,
        "glb_url": glb_url,
        "preview_url": png_url,
    }


def handler(job: dict) -> dict:
    t0 = time.time()
    job_input = job.get("input", {})
    paint = bool(job_input.get("paint", True))
    max_num_view = int(job_input.get("max_num_view", 6))
    texture_resolution = int(job_input.get("texture_resolution", 512))
    target_faces = job_input.get("target_faces")
    remove_bg = bool(job_input.get("remove_bg", True))
    return_image = bool(job_input.get("return_image", False))

    raw_name = job_input.get("name") or job_input.get("prompt") or "asset"
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_name).strip("_")[:48] or "asset"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # 1) Input image (direct or Text->Image)
        t_img0 = time.time()
        img, source_mode = load_input_image(job_input)
        ref_png_path = str(tmp / "reference.png")
        img.save(ref_png_path)
        t_img = round(time.time() - t_img0, 2)

        # 2) Background removal
        if remove_bg:
            print("[rembg] Removing background...", flush=True)
            rembg = BackgroundRemover()
            img_rgba = rembg(img.convert("RGB"))
            del rembg
            free_memory()
        else:
            img_rgba = img.convert("RGBA")
        clean_png_path = str(tmp / "input_rgba.png")
        img_rgba.save(clean_png_path)

        # 3) Shape generation (Hunyuan3D-2.1)
        t_shape0 = time.time()
        print("[shape] Loading Hunyuan3D-2.1 Shape...", flush=True)
        shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2.1")
        print("[shape] Generating 3D mesh...", flush=True)
        mesh = shape_pipe(image=img_rgba)[0]
        del shape_pipe
        free_memory()

        if target_faces:
            try:
                mesh = mesh.simplify_quadric_decimation(face_count=int(target_faces))
            except Exception as e:
                print(f"[warn] decimation skipped: {e}", flush=True)

        shape_glb = str(tmp / "shape.glb")
        mesh.export(shape_glb)
        del mesh
        free_memory()
        t_shape = round(time.time() - t_shape0, 2)
        print(f"[shape] Done in {t_shape}s and unloaded.", flush=True)

        # 4) PBR Texture painting (Hunyuan3D-2.1)
        t_paint = 0.0
        final_glb = shape_glb
        if paint:
            t_paint0 = time.time()
            print(f"[paint] Loading Hunyuan3D-2.1 PBR Paint (views={max_num_view}, res={texture_resolution})...", flush=True)
            conf = Hunyuan3DPaintConfig(max_num_view, texture_resolution)
            conf.realesrgan_ckpt_path = os.path.join(APP_DIR, "hy3dpaint/ckpt/RealESRGAN_x4plus.pth")
            conf.multiview_cfg_path = os.path.join(APP_DIR, "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml")
            conf.custom_pipeline = os.path.join(APP_DIR, "hy3dpaint/hunyuanpaintpbr")
            paint_pipe = Hunyuan3DPaintPipeline(conf)
            textured_glb = str(tmp / f"{slug}.glb")
            print("[paint] Synthesizing PBR textures...", flush=True)
            final_glb = paint_pipe(
                mesh_path=shape_glb,
                image_path=clean_png_path,
                output_mesh_path=textured_glb,
            )
            del paint_pipe
            free_memory()
            t_paint = round(time.time() - t_paint0, 2)
            print(f"[paint] Done in {t_paint}s and unloaded.", flush=True)

        glb_bytes = Path(final_glb).read_bytes()
        stats_mesh = trimesh.load(final_glb, force="mesh")

        result = {
            "source_mode": source_mode,
            "painted_pbr": paint,
            "glb_size_bytes": len(glb_bytes),
            "vertices": int(len(stats_mesh.vertices)) if hasattr(stats_mesh, "vertices") else None,
            "faces": int(len(stats_mesh.faces)) if hasattr(stats_mesh, "faces") else None,
            "timings_sec": {
                "image": t_img,
                "shape": t_shape,
                "paint": t_paint,
                "total": round(time.time() - t0, 2),
            },
        }

        b2_info = maybe_upload_b2(final_glb, ref_png_path, slug)
        if b2_info:
            result.update(b2_info)
        else:
            result["glb_base64"] = base64.b64encode(glb_bytes).decode("ascii")

        if return_image:
            result["reference_png_base64"] = base64.b64encode(Path(ref_png_path).read_bytes()).decode("ascii")

        return result


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
