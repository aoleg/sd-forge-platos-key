# Plato's Key for Forge Neo

One Qwen 3.5 9B text encoder for three image models in Forge Neo: MOSS-Image, Krea 2 and MiniMax-H3-Image.

Every one of these models reads your prompt through a language model, its text encoder, and each was built around a different one. This extension lets Krea 2 and MiniMax-H3-Image read the prompt through the Qwen 3.5 9B encoder instead of their own. MOSS-Image already uses that encoder, so it needs nothing.

**Status: in development.** The extension is not usable yet, and no picture has been made with it. What follows says what it is for.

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

## Licence

GPL-3.0, see [LICENSE](LICENSE). The key files and the models have their own licences, stated on their pages.
