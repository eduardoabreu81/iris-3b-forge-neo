# Iris 3B support for reForge (Panchovix)
# Iris as a ComfyUI model, for reForge's own loader and sampler: the extension's DiT (native/transformer.py) on ComfyUI's
# layers, denoising RGB pixels, with Krea 2's text encoder (the same Qwen3-VL 4B, system turn and 12 layers).
# Imports ComfyUI: only reforge.py loads this module.

import comfy.conds
import comfy.latent_formats
import comfy.model_base
import comfy.patcher_extension
import comfy.supported_models_base
import torch

from . import contracts, tasks
from .native.text_layout import HIDDEN_LAYERS, TEXT_LENGTH
from .native.transformer import IrisDiT

FAMILY = "Iris"  # reForge names a family after its ComfyUI class


def text_states(states: torch.Tensor, mask=None) -> torch.Tensor:
    """Krea 2's conditioning [B, T, layers * D], the prompt and the end of its turn, as the DiT takes it: the raw states
    [B, TEXT_LENGTH, layers, D], zeros after the text (where the DiT reads the mask from)."""
    states = states.unflatten(-1, (len(HIDDEN_LAYERS), -1))
    if mask is not None:
        states = states * mask.to(states)[:, :, None, None]
    states = states[:, :TEXT_LENGTH]
    return torch.nn.functional.pad(states, (0, 0, 0, 0, 0, TEXT_LENGTH - states.shape[1]))


class ComfyIrisDiT(IrisDiT):
    def __init__(self, image_model=None, dtype=None, device=None, operations=None, **config):
        super().__init__(operations=operations, dtype=dtype, device=device, **config)
        self.dtype = dtype

    def forward(self, x, timestep, context, control=None, transformer_options={}, **kwargs):  # noqa: B006
        wrappers = comfy.patcher_extension.get_all_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
                                                            transformer_options)
        return comfy.patcher_extension.WrapperExecutor.new_class_executor(self._run, self, wrappers).execute(
            x, timestep, context, control, transformer_options, **kwargs)

    def _run(self, x, timestep, context, control=None, transformer_options={}, **kwargs):  # noqa: B006
        return IrisDiT.forward(self, x, timestep, context, transformer_options=transformer_options)


class IrisModel(comfy.model_base.BaseModel):
    def __init__(self, model_config, model_type=comfy.model_base.ModelType.FLOW, device=None):
        super().__init__(model_config, model_type, device=device, unet_model=ComfyIrisDiT)

    def extra_conds(self, **kwargs):
        out = super().extra_conds(**kwargs)
        states = kwargs.get("cross_attn")
        if states is not None:
            out["c_crossattn"] = comfy.conds.CONDRegular(text_states(states, kwargs.get("attention_mask")))
        return out

    def memory_required(self, input_shape, cond_shapes={}):  # noqa: B006
        if contracts.current_task() == tasks.RESTORE:
            # the pass only ever holds one tile of the picture
            input_shape = [*input_shape[:2], *(min(side, tasks.TILE) for side in input_shape[2:])]
        return super().memory_required(input_shape, cond_shapes=cond_shapes)


class Iris(comfy.supported_models_base.BASE):
    unet_config = {"image_model": "iris"}
    unet_extra_config = {}
    # the DiT embeds sigma * 1000; the "Iris" schedule carries its own shift
    sampling_settings = {"shift": 4.0, "multiplier": 1000}
    latent_format = comfy.latent_formats.ChromaRadiance  # RGB pixels in [-1, 1]
    memory_usage_factor = 0.05  # as Nynxz's ComfyUI-Iris
    supported_inference_dtypes = [torch.bfloat16, torch.float16, torch.float32]
    vae_key_prefix = ["vae."]
    text_encoder_key_prefix = ["text_encoders."]

    def get_model(self, state_dict, prefix="", device=None):
        return IrisModel(self, device=device)

    def clip_target(self, state_dict={}):  # noqa: B006
        return None
