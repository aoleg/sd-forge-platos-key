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

This extension brings other people's work to Forge Neo. The idea and the file formats are theirs.

- **The method** is Plato's Key, by Vivien Cheng, Jerry Liu, Morris Yau and Chris Ré of Stanford Hazy Research: [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key). A "key" is a small file that translates what one text encoder says into what another would have said. It is calculated in one step from pairs of examples, with no training of the image model or of either encoder.
- **The first key for Krea 2**, and the file format our keys use, are from [ComfyUI-PlatoKeys](https://github.com/Nynxz/ComfyUI-PlatoKeys) by Nynxz. Nynxz's key files are published at [nynxz/PlatoKeys](https://huggingface.co/nynxz/PlatoKeys).
- **The key for MiniMax-H3-Image**, and its file format, are from [ComfyUI-H3-Text-Encoders](https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders) by Alisson Anjos. The key files are published at [Alissonerdx/TE-PK-Minimax-H3](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3).
- **The text encoder** is Qwen 3.5 9B by the Qwen team at Alibaba, in the single-file form published at [Comfy-Org/Qwen3.5](https://huggingface.co/Comfy-Org/Qwen3.5).
- **Our keys for Krea 2** were fitted and trained by us with the Plato's Key method, in Nynxz's file format, and are published at [aoleg/qwen3.5-9b-krea2-platos-keys](https://huggingface.co/aoleg/qwen3.5-9b-krea2-platos-keys). See [Which key](#which-key).

The code of this extension was written for Forge Neo and takes no code from either ComfyUI pack. Key files are not part of this repository. When no key is next to the text encoder, the extension downloads our keys from [our Hugging Face page](https://huggingface.co/aoleg/qwen3.5-9b-krea2-platos-keys), and from nowhere else.

## Install

1. In Forge Neo, open **Extensions**, then **Install from URL**.
2. Paste `https://github.com/aoleg/sd-forge-platos-key` and press **Install**.
3. Close Forge Neo completely and start it again.

The extension adds nothing to the screen. It works through the **VAE / Text Encoder** box you already use. If it cannot work with your version of Forge Neo, it says so in the console when Forge starts and leaves Forge as it was.

## Using it with Krea 2

### The files you need

| File | What it is | Size |
|---|---|---|
| `qwen3.5_9b_int8_convrot.safetensors` | The Qwen 3.5 9B text encoder, from [Comfy-Org/Qwen3.5](https://huggingface.co/Comfy-Org/Qwen3.5/tree/main/text_encoders) | 9.7 GB |
| A key for Krea 2 | The file that translates what the encoder says into what Krea 2 reads. See [Which key](#which-key). | 252 or 416 MB |

If you already use MOSS-Image, you already have the encoder: it is the same file.

Put the encoder in your text encoder folder: `models/text_encoder` inside Forge Neo, or the folder you gave Forge with `--text-encoder-dirs`. A key must be in the same folder as the encoder.

You do not have to get the keys yourself. The first time you generate with Krea 2 and the Qwen 3.5 encoder, if no key is next to the encoder, the extension downloads both of our keys from [aoleg/qwen3.5-9b-krea2-platos-keys](https://huggingface.co/aoleg/qwen3.5-9b-krea2-platos-keys) into that folder: 668 MB, once, each checked against its SHA-256. From then on it finds them there. If you download them by hand, put them next to the encoder file.

### Which key

Our keys are published at [aoleg/qwen3.5-9b-krea2-platos-keys](https://huggingface.co/aoleg/qwen3.5-9b-krea2-platos-keys) (AGPL-3.0). Its page describes how they were made and what we measured.

| Key | Size | For the text encoder |
|---|---|---|
| `qwen35_9b_to_qwen3vl_4b_krea2_pieces2_residual2.safetensors` | 416 MB | Qwen 3.5 9B, stock or the "heretic" variant |
| `qwen35_9b_flux3_upsampler_to_qwen3vl_4b_krea2_pieces2_ridge.safetensors` | 252 MB | The FLUX 3 prompt upsampler, a fine-tune of Qwen 3.5 9B |

**The key for Qwen 3.5 9B** has two parts in one file: a linear key fitted on about 23,500 image prompts, and the projector, a small trained network on top of it. The prompts were real captions in English and Russian, general prompts, English versions of captions with Russian lettering, and a smaller share in German, Japanese and Chinese. Compared with Nynxz's first key, which was fitted on English prompts, it gets Russian lettering right much more often and follows English prompts as well. The projector brings it about 7 % closer to what Krea 2's own encoder gives, and adds about 0.1 seconds to the encoding of each prompt, not to each sampling step.

**The upsampler key** is for the FLUX 3 prompt upsampler, a version of Qwen 3.5 9B retrained to write image prompts. It is a good writer for Prompt Expansion, but its lettering in pictures is clearly weaker than with the stock encoder, even with its own key.

Nynxz's key (`qwen35_9b_to_qwen3vl_4b_krea2_ridge.safetensors` from [nynxz/PlatoKeys](https://huggingface.co/nynxz/PlatoKeys)) still works if you put it next to the encoder by hand. It is not downloaded.

### Several keys in one folder

You can keep both of our keys next to the encoder. Each carries a short sample of the encoder it was fitted on. At the first prompt after the model loads, the extension compares the selected encoder with these samples and uses the key that fits it. To force one key, select it in the **VAE / Text Encoder** box.

A key without a sample, such as Nynxz's key, is left unused when keys with samples are beside it. Two keys without samples are an error that asks you to select one.

### Setting it up

1. Select your **Krea 2** checkpoint as usual.
2. In the **VAE / Text Encoder** box, select:
   - Krea 2's VAE, the one you use now (for example `qwen_image_vae.safetensors`);
   - `qwen3.5_9b_int8_convrot.safetensors`.
3. Remove Krea 2's own text encoder from that box (the `qwen3vl_4b_...` file). With both selected, the model does not load, and the console says why.
4. Generate. Your sampler, steps and other settings stay as they are for Krea 2.

You do not need to select the key. Select it in the same box only to use one key out of several in that folder.

Forge Neo remembers the box for each UI preset, so your Krea 2 preset keeps this choice.

### How to tell it works

With one key in the folder, the console shows when the model loads:

```
[Plato's Key] Krea 2 reads its prompt through qwen3.5_9b_int8_convrot.safetensors and the key qwen35_9b_to_qwen3vl_4b_krea2_pieces2_residual2.safetensors. The model's own text encoder is not loaded.
```

With several keys, it lists them when the model loads, and at the first prompt it says which one it uses:

```
[Plato's Key] This text encoder matches qwen35_9b_to_qwen3vl_4b_krea2_pieces2_residual2.safetensors (probe 1.000; qwen35_9b_flux3_upsampler_to_qwen3vl_4b_krea2_pieces2_ridge.safetensors 0.966).
```

If something is wrong (no key, two keys without samples, two text encoders), the model does not load, and the message says what to change.

The picture's parameters name the key only when you selected it in the box. A key found by the extension is named in the console, not in the picture.

### Going back

Select Krea 2's own text encoder in the **VAE / Text Encoder** box again, in place of the Qwen 3.5 file. With Krea 2's own encoder selected, the extension does nothing.

### Good to know

- **Lettering.** In our test, a poster prompt in a Russian and an English version over four seeds each, Qwen 3.5 9B with our key spelled 38 of 48 lines right, and Krea 2's own encoder 39: 20 against 18 in Russian, 18 against 21 in English. Krea 2's own encoder makes small spelling slips; Qwen 3.5 9B now and then moves words from one line to another. Latin words inside a Russian prompt often come out in Cyrillic letters, where Krea 2's own encoder keeps them Latin. With the FLUX 3 upsampler and its own key, 13 of 24 Russian lines were right.
- **Languages.** Our keys come closest for English and Russian prompts. German, Japanese and Chinese had a smaller share in its fitting, and other languages none.
- **Edits.** Reference pictures still reach Krea 2. Only the text encoder does not see them: the key translates text, not pictures. The console says so once.
- **Prompt weights** such as `(word:1.3)` have no effect, as with Krea 2's own encoder in Forge Neo.
- **Memory.** The Qwen 3.5 encoder takes about 8 GB on the graphics card, about as much as Krea 2's own encoder in bf16. The gain is one encoder file for several models and a larger, smarter encoder, not a smaller one.
- **Krea 2 NegPiP.** That extension finds the prompt inside Krea 2's template by Qwen3-VL token numbers, which the Qwen 3.5 encoder does not use. Turn it off while you use this extension.
- **Prompt Expansion.** Our [Prompt Expansion](https://github.com/aoleg/webui-prompt-expansion) extension should find the Qwen 3.5 encoder as its writer, as it does for MOSS-Image. This has not been checked yet.

## Licence

GPL-3.0, see [LICENSE](LICENSE). The key files and the models have their own licences, stated on their pages.
