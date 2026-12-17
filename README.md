<p align="center">
  <img src=".github/banner.jpg" alt="Iris 3B for Forge Neo banner"/>
</p>

# 🖼️ Iris 3B for Forge Neo

<div align="center">

[![Forge Neo](https://img.shields.io/badge/Forge-Neo-blue)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)
[![reForge](https://img.shields.io/badge/reForge-Gradio_6-blue)](https://github.com/Panchovix/stable-diffusion-webui-reForge)
[![Gradio](https://img.shields.io/badge/Gradio-4.40_%7C_6-orange)](https://gradio.app/)
[![Version](https://img.shields.io/badge/Version-0.4.0-brightgreen)](https://github.com/eduardoabreu81/iris-3b-forge-neo)
[![License](https://img.shields.io/badge/License-AGPL--3.0-green.svg)](LICENSE)

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) and [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)**

</div>

Generate with **[Iris 3B](https://huggingface.co/speridlabs/iris-3b)** inside Forge Neo or reForge, using the checkpoint, settings and Generate button you already know - an image model that paints every pixel directly, with no VAE, plus 4× image restoration, depth maps and 4-step turbo images, even on 8 GB GPUs.

> [!Important]
> This extension requires an up-to-date **Forge Neo** (the `neo` branch) or an up-to-date **reForge** (the `main` branch). On an older version it stays disabled and tells you so in the console - the WebUI itself keeps working as usual.

---

## 📋 Table of Contents

- [What's New](#-whats-new)
- [Features](#-features)
- [reForge](#-reforge)
- [Installation](#-installation)
- [Recommended Settings](#%EF%B8%8F-recommended-settings)
- [Tips](#-tips)
- [Credits](#-credits)

---

## 🆕 What's New

### v0.4.0 - Runs On reForge

- **Runs on reForge** - the same install now also works on [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge) (Panchovix, Gradio 6): text to image, img2img, batches, the Turbo and upscaler LoRAs, **Restore x4** and **Depth**. No reForge file is changed
- **Iris sampler and schedules on reForge** - **Iris DPM++ 2M**, **Iris** and **Iris Turbo** are added to its lists
- **Forge Neo unchanged** - the same pictures as v0.3.0, pixel for pixel

### v0.3.0 - Forge Neo's New Presets

- **Works with Forge Neo's new UI presets** - after Forge Neo's [presets update](https://github.com/Haoming02/sd-webui-forge-classic/pull/1680) the extension stayed disabled; it now loads on the new Forge Neo and on older ones. The preset is now called **Iris 3B** and shows in Forge's **Preset Editor**, where you can change it or save your own variants
- **Base and Turbo suggestions for Model Profiles** - with [Model Profiles](https://github.com/eduardoabreu81/sd-model-profiles-neo) installed, a **Base** profile (Iris DPM++ 2M, Iris, 50 steps, CFG 3) and a **Turbo** profile for the Turbo checkpoint (LCM, Iris Turbo, 4 steps, CFG 1) are suggested

Full version history: [Changelog](https://github.com/eduardoabreu81/iris-3b-forge-neo/wiki/Changelog) on the wiki.

---

## 🎯 Features

> [!Tip]
> Every example below, in full resolution and with its prompt and settings, is in the **[wiki](https://github.com/eduardoabreu81/iris-3b-forge-neo/wiki)**.

### 🖼️ Native Generation

<p align="center"><img src=".github/images/text-to-image.jpg" alt="Text-to-image examples with the INT8 and bf16 checkpoints" width="720"></p>

- Runs inside txt2img - no separate tab, no extra environment
- No VAE to choose: Iris paints the picture directly, and the live preview shows the real image as it forms
- Works with the Forge Neo model folders and the **VAE / Text Encoder** selector you already use
- Uses the same text encoder as Krea 2 - if you have Krea 2, you already have it
- Loads the bf16 and the lighter INT8 checkpoints - tested on an 8 GB RTX 2070

### ⚡ Turbo LoRA

<p align="center"><img src=".github/images/turbo.jpg" alt="The base model at 50 steps, the Turbo LoRA at 4 steps, and 4 steps without the LoRA" width="720"></p>

- The **[Iris-3B Turbo LoRA](https://huggingface.co/pentacoxian-dev/iris-3b-turbo-lora)** makes a 1024x1024 image in 4 steps - about 4 seconds on an RTX 2070
- **Iris Turbo** schedule in the **Schedule type** list, made for it
- Works with the bf16 and INT8 checkpoints

### 🔍 Restore x4

<p align="center"><img src=".github/images/restore.jpg" alt="A 256 px picture enlarged by bicubic, and restored with the upscaler LoRA and with the official upscaler" width="720"></p>

- **Iris 3B** accordion in img2img → **Restore x4**
- Restores and enlarges the picture four times in a single pass - a few seconds
- Use the **[upscaler LoRA](https://huggingface.co/nynxz/iris-3b/tree/main/loras)** with your Iris checkpoint, or the official upscaler as the checkpoint - they give practically the same result
- Large pictures are handled in pieces and blended, with no seams

### 🌊 Depth

<p align="center"><img src=".github/images/depth.jpg" alt="Two pictures and their depth maps" width="720"></p>

- **Iris 3B** accordion in img2img → **Depth**, with the Iris depth checkpoint
- A greyscale depth map of any picture, near is bright - ready for depth ControlNets
- Returned at the picture's own size

### 🔌 LoRA

- Iris LoRAs through Forge's usual `<lora:name:weight>` syntax
- Works with the bf16 and INT8 checkpoints alike, with **Patch LoRAs on-the-fly** on or off

### 🛡️ Safe by Design

- Changes no Forge Neo or reForge file - remove the extension and everything is as it was
- Checks your WebUI at startup and stays disabled if something it needs is missing
- Tells you what to change instead of making a wrong image - a depth checkpoint in txt2img, a setting Iris cannot use, a file made for another program
- Other models are not affected

---

## 🔁 reForge

The extension also runs on **[reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)** (Panchovix, Gradio 6), which does not know Iris 3B: the extension adds the model, its sampler and its schedules, without changing any reForge file.

- Put the files in the folders below, except the text encoder, which goes in `models/text_encoders` (with an "s"), and pick the checkpoint
- With **Text Encoder** on **Automatic**, reForge looks for `qwen3vl_4b_fp8_scaled`; choose yours in that list if it is another one
- **Restore x4** and **Depth** are in the same **Iris 3B** accordion in img2img
- **Hires. fix** works there
- At 50 steps the same seed gives nearly the same picture as on Forge Neo; with the Turbo LoRA it gives another composition

More in the wiki: **[Iris 3B on reForge](https://github.com/eduardoabreu81/iris-3b-forge-neo/wiki/reForge)**.

---

## 📦 Installation

1. Open Forge Neo or reForge
2. Go to **Extensions** → **Install from URL**
3. Paste: `https://github.com/eduardoabreu81/iris-3b-forge-neo`
4. Click **Install** and restart the WebUI
5. Place your Iris files in the usual folders:

| Part | File | Folder |
| :--- | :--- | :--- |
| Iris checkpoint | [`iris-3b_bf16`](https://huggingface.co/nynxz/iris-3b) or the lighter `iris-3b_int8_convrot` | `models/Stable-diffusion` |
| Qwen3-VL 4B text encoder | [`qwen3vl_4b_bf16`](https://huggingface.co/Comfy-Org/Qwen3-VL/tree/main/text_encoders) or `qwen3vl_4b_fp8_scaled` | `models/text_encoder` |
| Turbo LoRA (optional) | [`r2-1000/student.safetensors`](https://huggingface.co/pentacoxian-dev/iris-3b-turbo-lora), renamed to `iris-3b-turbo_r2-1000` | `models/Lora` |
| Upscaler LoRA (optional) | [`iris-3b-upscaler_r128`](https://huggingface.co/nynxz/iris-3b/tree/main/loras) | `models/Lora` |
| Turbo checkpoint (optional) | [`iris-3b-turbo_int8_convrot`](https://huggingface.co/eduardoabreu81/iris-3b-turbo) (3.4 GB) or `iris-3b-turbo_bf16` (6.7 GB), with the Turbo LoRA built in: LCM, Iris Turbo schedule, 4 steps, CFG 1 | `models/Stable-diffusion` |
| Depth checkpoint (optional) | [`iris-3b-depth_bf16`](https://huggingface.co/nynxz/iris-3b) or `iris-3b-depth_int8_convrot` | `models/Stable-diffusion` |

6. On Forge Neo, pick the **Iris 3B** UI preset (**iris** on an older Forge Neo), the checkpoint, and the text encoder under **VAE / Text Encoder**. On reForge, see [reForge](#-reforge)

---

## ⚙️ Recommended Settings

| Use | Sampler | Schedule type | Steps | CFG |
| :--- | :--- | :--- | :--- | :--- |
| **Images** | Iris DPM++ 2M | Iris | 50 (100 for the best quality) | 3 |
| **Turbo LoRA** at weight 1 | LCM | Iris Turbo | 4 | 1 |
| **Restore x4** and **Depth** | set by the extension | - | - | - |

Leave the **negative prompt** empty, and use about 1 megapixel with sides a multiple of 16: 1024x1024, 1152x896, 1280x832, 1344x768 or their portrait versions.

---

## 💡 Tips

- On Forge Neo, keep **Settings** → **VAE** → **VAE for Decoding** and **VAE for Encoding** on *Full* - Iris has no VAE, and the extension tells you if they are changed
- Small sizes such as 512x512 show square blocks - stay near 1 megapixel
- At 50 steps, flat areas such as a clear sky can show a few faint 16-pixel squares, on both WebUIs. They are hard to see at normal size, and did not show in our 4-step pictures
- **Hires. fix** is not supported yet on Forge Neo - generate at the final size instead
- Prompts are read up to about 295 tokens; longer ones are cut
- For **Restore x4**, write only the LoRA in the prompt: `<lora:iris-3b-upscaler_r128:1>`; with the official upscaler as the checkpoint, leave the prompt empty
- **Restore x4** works best on pictures of 256 to 512 px; bigger ones take longer
- For **Depth**, enlarge pictures smaller than about 600 px first - small ones come out blocky
- The official upscaler and the depth checkpoints only work with **Restore x4** and **Depth** - they cannot make new pictures
- img2img variations come out sharper than the input even at low denoising; to enlarge or clean up a picture, use **Restore x4**
- The Turbo LoRA follows backgrounds and styles less closely than the full 50 steps - use the base settings for the final picture
- On Forge Neo, before uninstalling, switch the UI preset to another one

---

## 📄 Credits

- **[Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)** by Haoming02
- **[Iris 3B](https://huggingface.co/speridlabs/iris-3b)** by Speridlabs - the model, its restoration and depth fine-tunes
- **[ComfyUI-Iris](https://github.com/envy-ai/ComfyUI-Iris)** by envy-ai - reference implementation of the model
- **[nynxz](https://huggingface.co/nynxz/iris-3b)** - the bf16, INT8 and depth checkpoints and the upscaler LoRA
- **[pentacoxian-dev](https://huggingface.co/pentacoxian-dev/iris-3b-turbo-lora)** - the Turbo LoRA

---

## 📜 License

AGPL-3.0 - see [LICENSE](LICENSE)

---

<div align="center">

Made with ❤️ for the Stable Diffusion community

**[Report Bug](https://github.com/eduardoabreu81/iris-3b-forge-neo/issues)** • **[Request Feature](https://github.com/eduardoabreu81/iris-3b-forge-neo/issues)** • **[☕ Ko-fi](https://ko-fi.com/eduardoabreu81)**

<sub>More Forge Neo extensions at <a href="https://eduardoabreu81.github.io/">eduardoabreu81.github.io</a></sub>

</div>
