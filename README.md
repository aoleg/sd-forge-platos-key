# Plato's Key for Forge Neo

Work in progress. Nothing here is usable yet.

One Qwen 3.5 9B text encoder file for three image models in Forge Neo: MOSS-Image, Krea 2 and MiniMax-H3-Image. MOSS-Image uses that encoder as it is. For Krea 2 and MiniMax-H3-Image the extension turns its hidden states into the conditioning each model expects, with a published "Plato's Key": a linear map fitted in closed form between two text encoders. The model's own text encoder is then never loaded.

## Credits

- Plato's Key: Vivien Cheng, Jerry Liu, Morris Yau and Chris Ré, [Stanford Hazy Research](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key).
- The Krea 2 key and its file layout: [Nynxz/ComfyUI-PlatoKeys](https://github.com/Nynxz/ComfyUI-PlatoKeys).
- The MiniMax-H3 key and its file layout: [alisson-anjos/ComfyUI-H3-Text-Encoders](https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders).

The code of this extension is written for Forge Neo and takes no code from either pack. Key files are not part of this repository.

## Licence

GPL-3.0, see [LICENSE](LICENSE).
