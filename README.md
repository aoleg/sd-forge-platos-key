# Plato's Key for Forge Neo

One Qwen 3.5 9B text encoder for three image models in Forge Neo: MOSS-Image, Krea 2 and MiniMax-H3-Image.

Every one of these models reads your prompt through a language model, its text encoder, and each was built around a different one. This extension lets Krea 2 and MiniMax-H3-Image read the prompt through the Qwen 3.5 9B encoder instead of their own. MOSS-Image already uses that encoder, so it needs nothing.

**Status: experimental.**

| Model | State |
|---|---|
| Krea 2 | Ready to try. See [Using it with Krea 2](#using-it-with-krea-2). |
| MOSS-Image | Nothing to do: the Qwen 3.5 9B encoder is its own. |
| MiniMax-H3-Image | Not yet. With the Qwen 3.5 encoder selected, H3-Image does not load; support comes in a later version. |

## Why

### A better fit between the image model and its text encoder

**Krea 2 with a smarter encoder.** Krea 2 is an unusually clever image model, and it ships with a small text encoder of 4 billion parameters. We wanted to see what it does with a larger and more capable one, the 9 billion parameter Qwen 3.5.

**MiniMax-H3-Image with an encoder that fits a home computer.** H3-Image was built around a text encoder of 32 billion parameters. Even in its most compact form that file is 27 GB, more than most graphics cards hold, and it has to make room for the image model on every prompt. The usual way out is the 4 billion parameter encoder that Pruna AI made for it. Qwen 3.5 9B sits between the two: under 10 GB, about a third of the original, and about twice the size of Pruna's.

**One file instead of three.** If you use more than one of these models, you keep one text encoder on disk, and Forge Neo loads the same one whichever model you switch to.

### The text encoder as a prompt writer

There is a second reason, and it has its own demands.

A text encoder is a complete language model, so it can also write. Our [Prompt Expansion](https://github.com/aoleg/webui-prompt-expansion) extension uses the encoder that is already loaded to turn a short prompt into a long, concrete one before the picture is made, with no second model in memory. That only works well when the same encoder is good at two different jobs: writing sensible text, and being understood by the image model. In our experience few encoders are good at both.

- **Krea 2's own 4B encoder** can write, but it is the weaker writer. It needs longer and more careful instructions, and it drifts away from them more easily. Qwen 3.5 9B followed instructions most closely and wrote the best text of all the encoders we tested.
- **Pruna's 4B encoder for H3-Image** was retrained to serve the image model, and it paid for that with its writing. As a prompt writer it invents words for signs, gets facts wrong, and now and then breaks off to talk to itself. To get usable text we had to build a hybrid: the original Qwen3-VL 4B, as Qwen published it, for the writing, joined to Pruna's small connector that speaks to the image model.
- **Molmo2-8B**, which we also tried with H3-Image, writes coherent text. Its weak point is the other job. The translation layer between it and the image model is limited: Russian words that the text spelled correctly in Cyrillic came out on the pictures in Latin letters (ЦЕНТР drawn as CENTR). Other non-Latin scripts are likely to suffer the same way.

So each of the smaller encoders gives something up: one writes poorly, one had to be rebuilt from two parts, one loses a whole alphabet on the way to the picture. Qwen 3.5 9B is the best writer we have measured, and its file is the complete, unmodified model. We hope it turns out to be the definite answer: one encoder that both writes the prompt well and gets it to the image model intact. Whether it is, the pictures will have to show.

## Where this comes from

This extension brings other people's work to Forge Neo. The idea and the key files are theirs.

- **The method** is Plato's Key, by Vivien Cheng, Jerry Liu, Morris Yau and Chris Ré of Stanford Hazy Research: [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key). A "key" is a small file that translates what one text encoder says into what another would have said. It is calculated in one step from pairs of examples, with no training of the image model or of either encoder.
- **The key for Krea 2**, and the file format it comes in, are from [ComfyUI-PlatoKeys](https://github.com/Nynxz/ComfyUI-PlatoKeys) by Nynxz. The key files are published at [nynxz/PlatoKeys](https://huggingface.co/nynxz/PlatoKeys).
- **The key for MiniMax-H3-Image**, and its file format, are from [ComfyUI-H3-Text-Encoders](https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders) by Alisson Anjos. The key files are published at [Alissonerdx/TE-PK-Minimax-H3](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3).
- **The text encoder** is Qwen 3.5 9B by the Qwen team at Alibaba, in the single-file form published at [Comfy-Org/Qwen3.5](https://huggingface.co/Comfy-Org/Qwen3.5).

The code of this extension was written for Forge Neo and takes no code from either ComfyUI pack. Key files are not part of this repository; the extension downloads the one it needs from its authors' page.

## Install

1. In Forge Neo, open **Extensions**, then **Install from URL**.
2. Paste `https://github.com/aoleg/sd-forge-platos-key` and press **Install**.
3. Close Forge Neo completely and start it again.

The extension adds nothing to the screen. It works through the **VAE / Text Encoder** box you already use. If it cannot work with your version of Forge Neo, it says so in the console when Forge starts and leaves Forge as it was.

## Using it with Krea 2

### The files you need

| File | Where to get it | Size | Where to put it |
|---|---|---|---|
| `qwen3.5_9b_int8_convrot.safetensors` | [Comfy-Org/Qwen3.5](https://huggingface.co/Comfy-Org/Qwen3.5/tree/main/text_encoders) | 9.7 GB | Your text encoder folder |
| `qwen35_9b_to_qwen3vl_4b_krea2_ridge.safetensors` (the key) | Downloaded by the extension, or by hand from [nynxz/PlatoKeys](https://huggingface.co/nynxz/PlatoKeys/tree/main/krea2) | 252 MB | The same folder as the encoder |

If you already use MOSS-Image, you already have the encoder: it is the same file.

Your text encoder folder is `models/text_encoder` inside Forge Neo, or the folder you gave Forge with `--text-encoder-dirs`.

You do not have to download the key yourself. The first time you generate with Krea 2 and the Qwen 3.5 encoder, the extension downloads it into the encoder's folder (once, with a check that it is the right file) and finds it there from then on. If you download it by hand, put it next to the encoder file.

### Setting it up

1. Select your **Krea 2** checkpoint as usual.
2. In the **VAE / Text Encoder** box, select:
   - Krea 2's VAE, the one you use now (for example `qwen_image_vae.safetensors`);
   - `qwen3.5_9b_int8_convrot.safetensors`.
3. Remove Krea 2's own text encoder from that box (the `qwen3vl_4b_...` file). With both selected, the model does not load, and the console says why.
4. Generate. Your sampler, steps and other settings stay as they are for Krea 2.

You do not need to select the key. Select it in the same box only if you keep more than one Krea 2 key in that folder; the extension then asks you to.

Forge Neo remembers the box for each UI preset, so your Krea 2 preset keeps this choice.

### How to tell it works

When the model loads, the console shows:

```
[Plato's Key] Krea 2 reads its prompt through qwen3.5_9b_int8_convrot.safetensors and the key qwen35_9b_to_qwen3vl_4b_krea2_ridge.safetensors. The model's own text encoder is not loaded.
```

If something is wrong (no key, two keys, two text encoders), the model does not load, and the message says what to change.

### Going back

Select Krea 2's own text encoder in the **VAE / Text Encoder** box again, in place of the Qwen 3.5 file. With Krea 2's own encoder selected, the extension does nothing.

### Good to know

- **Accuracy depends on the language.** The key was fitted on English image prompts. Compared with Krea 2's own encoder, the conditioning comes closest for English prompts, a little less close when an English prompt holds Russian lettering (`a sign reading "ГАСТРОНОМ"`), and clearly less close for prompts written entirely in Russian or Portuguese. What this does to the pictures is what testing will show.
- **Edits.** Reference pictures still reach Krea 2. Only the text encoder does not see them: the key translates text, not pictures. The console says so once.
- **Prompt weights** such as `(word:1.3)` have no effect, as with Krea 2's own encoder in Forge Neo.
- **Memory.** The Qwen 3.5 encoder takes about 8 GB on the graphics card, about as much as Krea 2's own encoder in bf16. The gain is one encoder file for several models and a larger, smarter encoder, not a smaller one.
- **Krea 2 NegPiP.** That extension finds the prompt inside Krea 2's template by Qwen3-VL token numbers, which the Qwen 3.5 encoder does not use. Turn it off while you use this extension.
- **Prompt Expansion.** Our [Prompt Expansion](https://github.com/aoleg/webui-prompt-expansion) extension should find the Qwen 3.5 encoder as its writer, as it does for MOSS-Image. This has not been checked yet.

## Licence

GPL-3.0, see [LICENSE](LICENSE). The key files and the models have their own licences, stated on their pages.
