"""reForge CPU check of the Iris 3B port, with a toy model (no weights, no GPU).
Not part of the unittest suite (it needs a reForge install). From the reForge folder, with its venv:
    venv\\Scripts\\python.exe <extension>\\tests\\reforge_cpu_check.py <extension folder>"""
import gzip
import json
import os
import sys
import tempfile
import types

REFORGE = os.getcwd()
EXT = sys.argv[1]
sys.argv = sys.argv[:1]  # the WebUI's own argument parser reads the command line when its modules load
sys.path[:0] = [REFORGE, EXT, os.path.join(REFORGE, "extensions-builtin", "Lora")]

import torch  # noqa: E402

import comfy.cli_args  # noqa: E402

comfy.cli_args.args.cpu = True
from modules import initialize  # noqa: E402

initialize.imports()  # the WebUI's import order (its modules import each other)
from modules import shared_init  # noqa: E402

shared_init.initialize()  # the WebUI's options, as at startup (no model loads)
import comfy.model_detection  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.sd1_clip  # noqa: E402
import comfy.supported_models  # noqa: E402
import comfy.text_encoders.krea2 as krea2  # noqa: E402
import networks  # noqa: E402  reForge's built-in LoRA extension
from modules import sd_samplers, sd_schedulers  # noqa: E402
from modules_forge import families, native_pipeline, role_loader, sampling_host  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

from forge_iris import checkpoints, contracts, reforge, script, tasks  # noqa: E402
from forge_iris.native import kernels, scheduler  # noqa: E402
from forge_iris.native.detect import detect  # noqa: E402
from forge_iris.native.sampler import sample_iris_dpmpp_2m  # noqa: E402
from forge_iris.native.text_layout import PREFIX, SUFFIX, TEXT_LENGTH  # noqa: E402
from forge_iris.native.transformer import IrisConfig, IrisDiT  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))


def close(a, b, tolerance=2e-4):
    return a.shape == b.shape and torch.allclose(a.float(), b.float(), atol=tolerance, rtol=tolerance)


def off(a, b):
    return f"{(a.float() - b.float()).abs().max():.1e} of {b.abs().max():.1e}"


check("reforge.available()", reforge.available())
problems = reforge.check()
check("reforge.check() finds nothing missing", not problems, "; ".join(problems))
counts = len(comfy.supported_models.models)
reforge.apply()
reforge.apply()  # a UI reload imports the script again
check("the model is registered once", len(comfy.supported_models.models) == counts + 1)
labels = [x.label for x in sd_schedulers.schedulers]
check("the schedules are listed once", labels.count("Iris") == labels.count("Iris Turbo") == 1)
check("the sampler is listed once", [x.name for x in sd_samplers.all_samplers].count("Iris DPM++ 2M") == 1)
check("the pipeline is wrapped once", not hasattr(native_pipeline.sample.__wrapped__, "__wrapped__"))


def real(name):
    with gzip.open(os.path.join(EXT, "tests", "fixtures", f"{name}_header.json.gz"), "rt") as f:
        header = json.load(f)
    header.pop("__metadata__", None)
    return {k: torch.empty(v["shape"], device="meta", dtype=torch.bfloat16) for k, v in header.items()}


config = comfy.model_detection.model_config_from_unet(real("iris-3b_bf16"), "")
check("the real checkpoint is an Iris", type(config).__name__ == reforge.FAMILY)
family = families.describe(config)
check("its family", (family.name, family.label, family.kind, family.clip_type, family.sampling_mode, family.latent["channels"], family.latent["spatial"])
      == ("Iris", "Iris 3B", "image", "KREA2", "native", 3, 1))
check("no VAE file to choose", role_loader.pixel_space(family))
check("sampler and schedules are ones reForge runs", native_pipeline.check(family, "Iris DPM++ 2M", "Iris") is None and native_pipeline.check(family, "LCM", "Iris Turbo") is None)
check("the family's default sampler", native_pipeline.sampler_name("Iris DPM++ 2M") == family.defaults["sampler"], native_pipeline.sampler_name("Iris DPM++ 2M"))
try:
    comfy.model_detection.detect_unet_config(real("aikimi_iris-3b-int8"), "")
    told = False
except ValueError as e:
    told = str(e) == checkpoints.FOREIGN_MESSAGE
check("a build of another program is explained", told)

# the text: Krea 2's tokenizer and template, its prefix cut, Iris's length
tokenizer = krea2.Krea2Tokenizer()
inner = tokenizer.qwen3vl_4b.tokenizer
prefix, suffix = (inner.encode(x, add_special_tokens=False) for x in (PREFIX, SUFFIX))


def stripped(text):
    """The token ids whose states Krea 2's encoder returns, through its own code, with every state holding its position."""
    tokens = tokenizer.tokenize_with_weights(text)
    ids = [t[0] for t in tokens["qwen3vl_4b"][0]]
    original = comfy.sd1_clip.SD1ClipModel.encode_token_weights
    comfy.sd1_clip.SD1ClipModel.encode_token_weights = lambda self, pairs: (torch.arange(len(ids)).float()[None, None, :, None].expand(1, 12, -1, 4), None, {})
    try:
        states = krea2.Krea2TEModel.encode_token_weights(object.__new__(krea2.Krea2TEModel), tokens)[0]
    finally:
        comfy.sd1_clip.SD1ClipModel.encode_token_weights = original
    return [ids[int(i)] for i in states[0, :, 0]]


caption = "a red fox (leaping:1.3) over a brook, \"HELLO\""
for text in (caption, ""):
    check(f"the text stream of {text[:12]!r}", stripped(text) == inner.encode(text, add_special_tokens=False) + suffix)
long = "a quiet harbour at dawn with many small boats, " * 60
cut = reforge.fit_text(inner, long)
check("a prompt longer than the model reads is cut, its ending kept", len(stripped(cut)) == TEXT_LENGTH and stripped(cut)[-len(suffix):] == suffix, f"{len(stripped(cut))} tokens")
check("a blank prompt is the empty one", reforge.fit_text(inner, "  \n") == "")

# a toy Iris, loaded by ComfyUI as a file would be
torch.manual_seed(0)
toy = IrisDiT(IrisConfig(hidden_size=64, depth=4, dual_depth=2, num_heads=4, num_kv_heads=2, patch_size=4, ffn_hidden_size=48, refiner_ffn_hidden_size=40, text_len=300,
                         text_dim=32, text_lap_num_layers=12, text_lap_num_heads=32, text_lap_ffn_hidden_size=24, pixel_hidden_size=8, pixel_attn_hidden_size=32,
                         pixel_num_heads=4, pixel_depth=2, pixel_ffn_hidden_size=16))
with torch.no_grad():
    for parameter in toy.parameters():
        parameter.copy_(torch.randn_like(parameter) * 0.1 + (1.0 if parameter.ndim == 1 else 0.0) * 0.5)
weights = {k: v.clone() for k, v in toy.state_dict().items()}
reference = IrisDiT(**detect(weights)).eval()
reference.load_state_dict(weights, strict=True)
unet = comfy.sd.load_diffusion_model_state_dict(dict(weights), model_options={"dtype": torch.float32})
model = unet.model
check("ComfyUI builds the extension's model", type(model).__name__ == "IrisModel" and type(model.diffusion_model).__name__ == "ComfyIrisDiT")
loaded = model.diffusion_model.state_dict()
check("every weight arrived", loaded.keys() == weights.keys() and all(torch.equal(loaded[k].float(), weights[k]) for k in weights))


def plain(x, sigma, states):
    """The extension's DiT on torch's own layers and reference attention."""
    comfy_attention, kernels._comfy_attention = kernels._comfy_attention, None
    try:
        with torch.inference_mode():
            return reference(x, sigma * 1000, states)
    finally:
        kernels._comfy_attention = comfy_attention


def raw(flat):
    states = flat.unflatten(-1, (12, 32))
    return torch.nn.functional.pad(states, (0, 0, 0, 0, 0, 300 - states.shape[1]))


positive, negative = torch.randn(1, 20, 12 * 32), torch.randn(1, 5, 12 * 32)
x, sigma = torch.randn(2, 3, 24, 16), torch.tensor([0.7, 0.3])
states = raw(positive).expand(2, -1, -1, -1)
with torch.inference_mode():
    ours = model.diffusion_model(x, sigma * 1000, states, transformer_options={})
wanted = plain(x, sigma, states)
check("ComfyUI's layers and attention give the same velocity", close(ours, wanted) and wanted.abs().max() > 1e-2, off(ours, wanted))

# whole generations through reForge's sampler, against the same steps on the extension's model
STEPS, CFG = 5, 3.0


def plain_sample(p, family, unet, scheduled, latent, steps, cfg, sampler, scheduler, denoise=1.0, noise=None, mask=None, rows=None):
    """native_pipeline.sample without the prompt schedules: ComfyUI's guider and sampler on two encoded prompts."""
    sigmas = native_pipeline.sample_sigmas(p, family, unet, latent, steps, sampler, scheduler, denoise=denoise)
    return sampling_host.sample_native(unet, [[positive, {}]], [[negative, {}]], latent, seed=p.seeds[0], sampler=sampler, steps=steps,
                                       scheduler=scheduler, sigmas=sigmas, cfg=cfg, noise=noise)


sample = reforge.wrap_sample(plain_sample)
p = types.SimpleNamespace(seeds=[5], width=16, height=24, extra_generation_params={}, scripts=None)


def denoiser(cfg):
    def denoise(x, sigma, **kwargs):
        sigma = sigma[:1]
        v = plain(x, sigma.expand(x.shape[0]), raw(positive).expand(x.shape[0], -1, -1, -1))
        if cfg != 1.0:
            u = plain(x, sigma.expand(x.shape[0]), raw(negative).expand(x.shape[0], -1, -1, -1))
            v = u + cfg * (v - u)
        return x - sigma * v

    return denoise


noise, empty = torch.randn(2, 3, 24, 16), torch.zeros(2, 3, 24, 16)
result = sample(p, family, unet, None, empty, STEPS, CFG, "iris_dpmpp_2m", "iris", 1.0, noise=noise)
sigmas = scheduler.sigmas(STEPS)
wanted = sample_iris_dpmpp_2m(denoiser(CFG), sigmas[0] * noise, sigmas, disable=True)
check("text to image, Iris DPM++ 2M, a batch of 2", close(result, wanted, 2e-3), off(result, wanted))
picture = torch.rand(1, 3, 24, 16) * 2 - 1
part = native_pipeline.sample_sigmas(p, family, unet, picture, STEPS, "iris_dpmpp_2m", "iris", denoise=0.5)
check("the schedule for a denoising of 0.5", torch.allclose(part, scheduler.sigmas(2 * STEPS)[-STEPS - 1:]))
result = sample(p, family, unet, None, picture, STEPS, CFG, "iris_dpmpp_2m", "iris", 0.5, noise=noise[:1])
wanted = sample_iris_dpmpp_2m(denoiser(CFG), part[0] * noise[:1] + (1 - part[0]) * picture, part, disable=True)
check("image to image", close(result, wanted, 2e-3), off(result, wanted))
turbo = native_pipeline.sample_sigmas(p, family, unet, empty, 4, "lcm", "iris_turbo")
check("Iris Turbo at 4 steps", torch.allclose(turbo, torch.tensor([1.0, 12 / 13, 0.8, 4 / 7, 0.0]), atol=1e-4), str([round(float(s), 3) for s in turbo]))

# the single-pass tasks, on tiles the size of the toy
tasks.TILE = 16
for task, sigma in ((tasks.RESTORE, 0.5), (tasks.DEPTH, 1.0)):
    contracts.set_task(task)
    result = sample(p, family, unet, None, picture, 1, 1.0, "euler", "normal", 1.0)
    states = raw(positive)
    contracts.set_task(None)
    if task == tasks.RESTORE:
        wanted = picture - sigma * tasks.restore_forward(lambda tile: plain(tile, torch.tensor([sigma]), states), picture)
    else:
        wanted = plain(picture, torch.tensor([sigma]), states)
    check(f"{task}: one pass on the picture itself", close(result, wanted, 1e-3), off(result, wanted))
contracts.set_task(tasks.RESTORE)
large, tile = model.memory_required([1, 3, 4096, 4096]), model.memory_required([1, 3, 16, 16])
contracts.set_task(None)
check("restore plans memory for one tile", large == tile < model.memory_required([1, 3, 4096, 4096]))
tasks.TILE = 1024

# LoRAs through reForge's own extension: the Turbo LoRA's bare names with alpha and rank in the metadata, another FFN width
before = model.diffusion_model.state_dict()["blocks.2.mlp.w1.weight"].clone()
down, up = torch.randn(4, 64), torch.randn(40, 4)  # a LoRA made on an FFN 40 wide, the toy's is 48
with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "turbo.safetensors")
    save_file({"blocks.2.mlp.w1.lora_down": down, "blocks.2.mlp.w1.lora_up": up}, path, metadata={"alpha": "8", "rank": "4"})
    patched, _ = networks.load_lora_for_models(unet, None, load_file(path), 0.5, 0.0, filename=path)
    reforge_path = os.path.join(folder, "iris-3b-toy.safetensors")
    save_file({k: v.contiguous() for k, v in weights.items()}, reforge_path)
    check("the checkpoint's header is read", checkpoints.file_kind(reforge_path) == checkpoints.IRIS)
wanted = before + 0.5 * 2.0 * torch.nn.functional.pad(up @ down, (0, 0, 0, 8))
key = "diffusion_model.blocks.2.mlp.w1.weight"
import comfy.lora  # noqa: E402

got = comfy.lora.calculate_weight(patched.patches[key], before.clone(), key) if key in patched.patches else before
check("the Turbo LoRA's format, fitted to the FFN", close(got, wanted, 1e-4), f"{len(patched.patches)} layer")

# the script on reForge
script.REFORGE = True
script.selected_kind = lambda p: checkpoints.IRIS
sd_model = types.SimpleNamespace(family=family)
job = types.SimpleNamespace(sd_model=sd_model, prompt="a fox <lora:up:1>", negative_prompt="x", init_images=[Image.new("RGB", (100, 60))], image_mask=None, width=8, height=8, resize_mode=1,
                            denoising_strength=0.4, cfg_scale=3.0, batch_size=2, steps=50, sampler_name="x", scheduler="x", override_settings={}, extra_generation_params={}, enable_hr=False)
script.script_before_process(job, script.MODE_RESTORE)
check("Restore x4 sets one pass on the enlarged picture", contracts.current_task() == tasks.RESTORE and (job.width, job.height) == job.init_images[0].size == (1707, 1024)
      and (job.prompt, job.steps, job.cfg_scale, job.batch_size) == ("<lora:up:1>", 1, 1.0, 1), f"{job.width}x{job.height}")
pp = types.SimpleNamespace(image=job.init_images[0])
script.postprocess_image(job, pp)
check("and gives four times the input", pp.image.size == (400, 240))
script.postprocess(job)
check("the task does not outlive the generation", contracts.current_task() is None)
text = types.SimpleNamespace(sd_model=sd_model, enable_hr=True, init_images=None)
script.script_before_process(text)
check("Hires. fix is reForge's own", contracts._pending_error is None)
script.script_before_process(job, script.MODE_DEPTH)
ran = []
run = reforge.wrap_generate(lambda p: ran.append(p))
try:
    run(job)
except contracts.IrisError as e:
    ran.append(str(e))
check("Depth without its checkpoint stops with the message", ran == [script.DEPTH_CHECKPOINT])
contracts.set_pending_error(None)

print("ALL OK" if ok else "SOMETHING FAILED")
sys.stdout.flush()
os._exit(0 if ok else 1)  # ComfyUI's patcher complains while Python shuts down
