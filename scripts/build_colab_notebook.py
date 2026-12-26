"""Build the AirDraw Colab notebook without additional notebook dependencies."""
from airdraw.paths import PROJECT_ROOT
import json
from pathlib import Path
from textwrap import dedent


def cell(kind, source):
    item = {'cell_type': kind, 'metadata': {}, 'source': dedent(source).strip().splitlines(True)}
    if kind == 'code':
        item.update(execution_count=None, outputs=[])
    return item


cells = [
    cell('markdown', """
    # AirDraw · Google Colab

    Choose **Runtime → Change runtime type → GPU**, then run the cells in order.
    In AirDraw, use **Colab → Export drawing job** and upload the ZIP when prompted.
    A drawing job produces a realistic image. Set `MAKE_VIDEO = True` below to
    also generate motion. A scene job from the video workflow produces a video.
    Download the result ZIP and import its image or MP4 in AirDraw.

    GPU availability and usage limits depend on your Colab account. Model weights
    are downloaded to the runtime and can take several gigabytes. Review the
    output for changes in shape, color and motion. No paid API key is required.
    """),
    cell('code', """
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime in Colab, then rerun this cell.")
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
        "diffusers==0.33.1", "transformers==4.49.0", "accelerate==1.4.0",
        "huggingface_hub==0.29.3", "sentencepiece", "imageio[ffmpeg]"])
    print("GPU:", torch.cuda.get_device_name(0))
    """),
    cell('code', """
    from google.colab import files
    import io, zipfile
    from pathlib import Path
    from PIL import Image, ImageOps, ImageFilter
    from IPython.display import display

    MAKE_VIDEO = True  # Set False for a drawing-only image.
    uploaded = files.upload()
    if len(uploaded) != 1:
        raise ValueError("Upload exactly one AirDraw job ZIP.")
    data = next(iter(uploaded.values()))
    if len(data) > 24 * 1024 * 1024:
        raise ValueError("Job ZIP is too large.")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = set(z.namelist())
        if "prompt.txt" not in names or not ({"sketch.png", "scene.png"} & names):
            raise ValueError("Job must contain a drawing or scene and a prompt.")
        drawing = "sketch.png" in names
        image_name = "sketch.png" if drawing else "scene.png"
        for name, limit in [(image_name, 20*1024*1024), ("prompt.txt", 8192), ("motion.txt", 8192)]:
            if name in names and z.getinfo(name).file_size > limit:
                raise ValueError("Job input is too large.")
        source = Image.open(io.BytesIO(z.read(image_name)))
        if source.width * source.height > 4096 * 4096:
            raise ValueError("Image dimensions are too large.")
        source = source.convert("RGB")
        prompt = z.read("prompt.txt").decode("utf-8").strip()
        motion = z.read("motion.txt").decode("utf-8").strip() if "motion.txt" in names else prompt
        credits = z.read("credits.txt").decode("utf-8") if "credits.txt" in names and z.getinfo("credits.txt").file_size <= 8192 else ""
    if not prompt or not motion:
        raise ValueError("The job prompt is empty.")
    display(source)
    """),
    cell('code', """
    import gc
    from diffusers import StableDiffusionImg2ImgPipeline
    outdir = Path("/content/airdraw_results")
    outdir.mkdir(exist_ok=True)
    if credits:
        (outdir / "credits.txt").write_text(credits, encoding="utf-8")
    if drawing:
        image_pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            "stable-diffusion-v1-5/stable-diffusion-v1-5",
            torch_dtype=torch.float16, use_safetensors=True)
        image_pipe.enable_model_cpu_offload()
        initial = ImageOps.pad(source, (512, 512), color="white",
                               method=Image.Resampling.LANCZOS)
        with torch.inference_mode():
            result = image_pipe(prompt=prompt, image=initial, strength=0.65,
                num_inference_steps=35, guidance_scale=7.0,
                generator=torch.Generator("cpu").manual_seed(42)).images[0]
        result.save(outdir / "airdraw_image.png")
        display(result)
        del image_pipe
        gc.collect()
        torch.cuda.empty_cache()
    else:
        result = source
        result.save(outdir / "airdraw_image.png")
    (outdir / "motion.txt").write_text(motion, encoding="utf-8")
    """),
    cell('code', """
    # This cell can be rerun after a RAM crash once the image was saved.
    if "result" not in globals():
        import torch
        from PIL import Image, ImageOps, ImageFilter
        from pathlib import Path
        outdir = Path("/content/airdraw_results")
        result = Image.open(outdir / "airdraw_image.png").convert("RGB")
        motion = (outdir / "motion.txt").read_text(encoding="utf-8")
        MAKE_VIDEO, drawing = True, False
    if MAKE_VIDEO or not drawing:
        import gc
        from transformers import T5EncoderModel, T5Tokenizer
        from diffusers import LTXImageToVideoPipeline
        from diffusers.utils import export_to_video
        model_id = "Lightricks/LTX-Video"
        # Encode text first. Loading T5 and the video model together can exhaust
        # the RAM available on free Colab runtimes.
        tokenizer = T5Tokenizer.from_pretrained(model_id, subfolder="tokenizer", legacy=True)
        encoder = T5EncoderModel.from_pretrained(model_id, subfolder="text_encoder",
            torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map={"": 0})
        positive = motion + " Preserve the subject's colors, shape and markings."
        negative = "flicker, morphing, distorted anatomy, changing colors"
        tokens = tokenizer([positive, negative], padding="max_length", max_length=128,
                           truncation=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            embeddings = encoder(tokens.input_ids, attention_mask=tokens.attention_mask)[0].cpu()
        masks = tokens.attention_mask.bool().cpu()
        del encoder, tokenizer, tokens
        gc.collect()
        torch.cuda.empty_cache()
        size = (512, 320)
        background = ImageOps.fit(result, size, method=Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(24))
        foreground = ImageOps.contain(result, size, method=Image.Resampling.LANCZOS)
        background.paste(foreground, ((size[0]-foreground.width)//2, (size[1]-foreground.height)//2))
        video_pipe = LTXImageToVideoPipeline.from_pretrained(model_id, torch_dtype=torch.float16,
            text_encoder=None, tokenizer=None, low_cpu_mem_usage=True)
        video_pipe.enable_model_cpu_offload()
        if hasattr(video_pipe.vae, "enable_tiling"):
            video_pipe.vae.enable_tiling()
        with torch.inference_mode():
            frames = video_pipe(image=background, prompt_embeds=embeddings[:1].to("cuda"),
                prompt_attention_mask=masks[:1].to("cuda"),
                negative_prompt_embeds=embeddings[1:].to("cuda"),
                negative_prompt_attention_mask=masks[1:].to("cuda"),
                width=512, height=320, num_frames=73, num_inference_steps=40,
                guidance_scale=3.0, generator=torch.Generator("cpu").manual_seed(42)).frames[0]
        export_to_video(frames, str(outdir / "airdraw_motion.mp4"), fps=24)
        print("Video saved.")
    else:
        print("Image saved. Set MAKE_VIDEO = True and rerun for motion.")
    """),
    cell('code', """
    import shutil
    archive = shutil.make_archive("/content/airdraw_results", "zip", outdir)
    files.download(archive)
    """),
]

notebook = {'cells': cells, 'metadata': {'accelerator': 'GPU',
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
            'nbformat': 4, 'nbformat_minor': 4}
(PROJECT_ROOT / 'notebooks' / 'airdraw_colab.ipynb').write_text(
    json.dumps(notebook, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
