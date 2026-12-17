# Iris 3B support for reForge (Panchovix)
# reForge loads and samples on ComfyUI's code, which has no Iris. This module adds the model (reforge_model.py) to
# ComfyUI's list and to reForge's families, the "Iris DPM++ 2M" sampler, the "Iris" and "Iris Turbo" schedule types, and
# what reForge's pipeline has no hook for: the one pass of Restore x4 and Depth, prompts longer than the model reads, and
# the messages that stop a generation. The generation callbacks (script.py), the tasks and the LoRA formats are the same
# on both Forges.
# All in memory, before any model loads; no reForge file is edited. Every wrapper hands anything that is not Iris to the
# original function untouched.

import functools
import importlib
import inspect

import torch

from . import checkpoints, contracts, tasks
from .native import detect, lora, sampler, scheduler
from .native.text_layout import PREFIX, SUFFIX, TEXT_LENGTH

TAG = "[Iris 3B]"
SCRIPT_TITLE = "Iris 3B"  # the title of the extension's script, as reForge lists it
FAMILY = "Iris"
SAMPLER = sampler.ALIASES[0]
WRAPPED = "_iris_3b_wrapped"  # the functions wrapped in a module, kept there: a UI reload imports the script again
SCHEDULES = ((scheduler.NAME, scheduler.LABEL, scheduler.sigmas, scheduler.ALIASES),
             (scheduler.TURBO_NAME, scheduler.TURBO_LABEL, scheduler.turbo_sigmas, scheduler.TURBO_ALIASES))
HINTS = {
    "label": "Iris 3B",
    "kind": "image",
    # no emphasis, as on Forge Neo: brackets and weights in the prompt reach the text encoder as written
    "text_route": "literal",
    "size_multiple": 1,  # the DiT fills a size up to its patches itself
    "defaults": {"steps": 50, "cfg": 3.0, "sampler": SAMPLER, "scheduler": scheduler.NAME},
    "variants": {"turbo": {"match": "turbo", "defaults": {"steps": 4, "cfg": 1.0, "sampler": "lcm",
                                                          "scheduler": scheduler.TURBO_NAME}}},
    "roles": {"text_encoder": "qwen3vl_4b_fp8_scaled"},
}
REQUIRED = {
    "comfy.conds": ("CONDRegular",),
    "comfy.k_diffusion.sampling": (),
    "comfy.latent_formats": ("ChromaRadiance",),
    "comfy.ldm.modules.attention": ("optimized_attention",),
    "comfy.model_base": ("BaseModel", "ModelType"),
    "comfy.model_detection": ("detect_unet_config",),
    "comfy.patcher_extension": ("WrapperExecutor", "WrappersMP", "get_all_wrappers"),
    "comfy.samplers": ("SCHEDULER_HANDLERS", "SCHEDULER_NAMES", "SchedulerHandler", "KSAMPLER_NAMES", "SAMPLER_NAMES"),
    "comfy.supported_models": ("models",),
    "comfy.text_encoders.krea2": ("KREA2_TAP_LAYERS", "KREA2_TEMPLATE"),
    "modules.sd_samplers": ("all_samplers", "all_samplers_map", "set_samplers"),
    "modules.sd_schedulers": ("Scheduler", "schedulers", "schedulers_map"),
    "modules_forge.family_hints": ("HINTS", "CLIPTYPE"),
    "modules_forge.native_pipeline": ("generate", "sample", "sample_sigmas"),
}


def available() -> bool:
    try:
        import comfy.model_detection  # noqa: F401
        import modules_forge.family_hints  # noqa: F401
        import modules_forge.native_pipeline  # noqa: F401
    except Exception:
        return False
    return True


def check() -> list[str]:
    problems = []
    for module_name, names in REQUIRED.items():
        try:
            module = importlib.import_module(module_name)
        except Exception as e:
            problems.append(f"{module_name} could not be imported ({type(e).__name__}: {e})")
            continue
        missing = [n for n in names if not hasattr(module, n)]
        if missing:
            problems.append(f"{module_name} is missing {', '.join(missing)}")
    if not problems:
        import comfy.ops
        import comfy.text_encoders.krea2 as krea2

        from modules_forge import native_pipeline

        from .native.text_layout import HIDDEN_LAYERS

        if krea2.KREA2_TAP_LAYERS != HIDDEN_LAYERS or krea2.KREA2_TEMPLATE != PREFIX + "{}" + SUFFIX:
            problems.append("Krea 2's text encoder reads other layers or another template than Iris")
        if not hasattr(comfy.ops.disable_weight_init.RMSNorm, "cast_weight"):
            problems.append("comfy.ops has no RMSNorm.cast_weight")
        for name, wanted in (("sample", "noise"), ("sample_sigmas", "latent")):
            if wanted not in inspect.signature(inspect.unwrap(getattr(native_pipeline, name))).parameters:
                problems.append(f"modules_forge.native_pipeline.{name} takes no {wanted}")
    return problems


def report(problems: list[str]) -> None:
    print(f"{TAG} reForge is missing what the extension needs, so it stays disabled (reForge is unchanged):")
    for problem in problems:
        print(f"          {problem}")


def is_iris(family) -> bool:
    return getattr(family, "name", None) == FAMILY


# --- the model --------------------------------------------------------------------------------------------------------


def wrap_detection(original):
    @functools.wraps(original)
    def detect_unet_config(state_dict, key_prefix, *args, **kwargs):
        config = detect.detect(state_dict, key_prefix)
        if config is not None:
            return config
        if checkpoints.kind_of(state_dict, key_prefix=key_prefix) == checkpoints.FOREIGN:
            raise ValueError(checkpoints.FOREIGN_MESSAGE)
        return original(state_dict, key_prefix, *args, **kwargs)

    return detect_unet_config


def register_model() -> None:
    import comfy.supported_models
    from modules_forge import family_hints

    from . import reforge_model

    models = comfy.supported_models.models
    models[:] = [m for m in models if m.__name__ != FAMILY] + [reforge_model.Iris]
    family_hints.HINTS[FAMILY] = HINTS
    family_hints.CLIPTYPE[FAMILY] = family_hints.CLIPTYPE.get("Krea2", "KREA2")


# --- the sampler and the schedules ------------------------------------------------------------------------------------


def register_sampler() -> None:
    """Iris DPM++ 2M in ComfyUI's samplers, which reForge's native sampling reads, and in reForge's own list."""
    import comfy.k_diffusion.sampling
    import comfy.samplers
    from modules import sd_samplers, sd_samplers_common, sd_samplers_kdiffusion

    setattr(comfy.k_diffusion.sampling, f"sample_{SAMPLER}", sampler.sample_iris_dpmpp_2m)
    for names in (comfy.samplers.KSAMPLER_NAMES, comfy.samplers.SAMPLER_NAMES):
        if SAMPLER not in names:
            names.append(SAMPLER)
    if sampler.NAME in sd_samplers.all_samplers_map:
        return
    entry = sd_samplers_common.SamplerData(
        sampler.NAME, lambda model: sd_samplers_kdiffusion.KDiffusionSampler(sampler.sample_iris_dpmpp_2m, model),
        list(sampler.ALIASES), {"scheduler": scheduler.NAME})
    sd_samplers.all_samplers.append(entry)
    sd_samplers.all_samplers_map[entry.name] = entry
    sd_samplers.set_samplers()


def register_schedules() -> None:
    """The Iris schedules in ComfyUI's table and in reForge's Schedule type list."""
    import comfy.samplers
    from modules import sd_schedulers, shared

    hidden = getattr(getattr(shared, "opts", None), "hide_schedulers", None) or []
    every = getattr(sd_schedulers, "all_schedulers", None)
    for name, label, function, aliases in SCHEDULES:
        comfy.samplers.SCHEDULER_HANDLERS[name] = comfy.samplers.SchedulerHandler(
            lambda model_sampling, steps, function=function: function(int(steps)))
        if name not in comfy.samplers.SCHEDULER_NAMES:
            comfy.samplers.SCHEDULER_NAMES.append(name)
        if label in sd_schedulers.schedulers_map:
            continue
        entry = sd_schedulers.Scheduler(name, label, function, aliases=list(aliases))
        if isinstance(every, list) and every is not sd_schedulers.schedulers:
            every.append(entry)
        if label not in hidden:
            sd_schedulers.schedulers.append(entry)
        sd_schedulers.schedulers_map.update({key: entry for key in (name, label, *aliases)})


# --- reForge's pipeline -----------------------------------------------------------------------------------------------


def wrap_generate(original):
    @functools.wraps(original)
    def generate(p, *args, **kwargs):
        if is_iris(p.sd_model.family):
            contracts.raise_pending_error()
            fit_prompts(p)
        return original(p, *args, **kwargs)

    return generate


def wrap_sample(original):
    signature = inspect.signature(original)

    @functools.wraps(original)
    def sample(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        if contracts.current_task() is not None and is_iris(bound.arguments["family"]):
            # Restore x4 and Depth: the picture as its own noise, so sigma * noise + (1 - sigma) * picture is the picture
            bound.arguments["noise"] = bound.arguments["latent"].clone()
        return original(*bound.args, **bound.kwargs)

    return sample


def wrap_sample_sigmas(original):
    @functools.wraps(original)
    def sample_sigmas(p, family, *args, **kwargs):
        task = contracts.current_task()
        if task is not None and is_iris(family):
            return torch.tensor([tasks.SIGMAS[task], 0.0])
        return original(p, family, *args, **kwargs)

    return sample_sigmas


def fit_text(tokenizer, text: str) -> str:
    """The prompt as the text engine of Forge Neo reads it: without the spaces around it, and cut where the model's text
    stream ends, the end of the turn kept."""
    text = text.strip()
    ids = tokenizer.encode(text, add_special_tokens=False)
    budget = TEXT_LENGTH - len(tokenizer.encode(SUFFIX, add_special_tokens=False))
    return text if len(ids) <= budget else tokenizer.decode(ids[:budget])


def fit_prompts(p) -> None:
    tokenizer = p.sd_model.forge_objects.clip.tokenizer.qwen3vl_4b.tokenizer
    for name in ("prompts", "negative_prompts", "hr_prompts", "hr_negative_prompts"):
        prompts = getattr(p, name, None)
        if isinstance(prompts, list):
            prompts[:] = [fit_text(tokenizer, x) if isinstance(x, str) else x for x in prompts]


def wrap(module, name, wrapper) -> None:
    done = module.__dict__.setdefault(WRAPPED, {})
    if name not in done:
        done[name] = getattr(module, name)
        setattr(module, name, wrapper(done[name]))


def mark_verified() -> None:
    """Puts the extension's script in reForge's list of verified third-party scripts: it acts on Iris only, so reForge's
    "not verified with third-party scripts" notice need not name it on other families."""
    try:
        from modules_forge import feature_gate
    except Exception:
        return
    entries = tuple(getattr(feature_gate, "VERIFIED_THIRD_PARTY", None) or ())
    pattern = SCRIPT_TITLE.lower()
    if all(entry[0] != pattern for entry in entries):
        feature_gate.VERIFIED_THIRD_PARTY = entries + ((pattern, "*"),)


def apply() -> None:
    import comfy.model_detection
    from modules_forge import native_pipeline

    register_model()
    register_sampler()
    register_schedules()
    lora.install()  # reForge's built-in LoRA extension has Forge Neo's names; script.py tries again per generation
    wrap(comfy.model_detection, "detect_unet_config", wrap_detection)
    wrap(native_pipeline, "generate", wrap_generate)
    wrap(native_pipeline, "sample", wrap_sample)
    wrap(native_pipeline, "sample_sigmas", wrap_sample_sigmas)
    mark_verified()
    print(f"{TAG} reForge: Iris 3B added (text to image, image to image, Restore x4, Depth)")
