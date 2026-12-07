# OCR model setup (`OCRia-nano-1` + LiteParse)

OCR runs on CPU through **LiteParse** with LlamaIndex's **OCRia-nano-1** (`ocria-nano@1.0.1`). The weights are not in git; install them as described in the README section "Models".

Expected `models/ocria-nano/` (about 49 MB):

- `det.onnx`, `det.meta.json`: text line detector
- `router.onnx`: script/orientation router
- `rec_latin.onnx`, `rec_latin.u8.onnx`, `rec_latin.charset.json`: Latin recognizer (Spanish accents, `ñ`, `¿`, `¡`)
- `rec_cjk.*`, `rec_rtl.*`, `rec_world.*`: other script recognizers (required by LiteParse's manifest check)
- `tablenet.onnx`: table/layout model
- `runtime/onnxruntime.dll`: ONNX Runtime 1.31.1 for Windows x64 (downloaded together with the model)
- `manifest.json`, `LICENSE`

`lit models list` reports whether the package is complete (run it with `LITEPARSE_MODEL_DIR` pointing at `models/`).

On Linux/macOS the Windows DLL does not apply: `lit models pull` fetches the matching ONNX Runtime, or set `ORT_DYLIB_PATH` to a local `libonnxruntime.so` / `.dylib`.

## License

`LiteParse` is Apache-2.0. The OCRia-nano-1 weights are governed by `models/ocria-nano/LICENSE` (`ocria-nano-1-license`: free for personal use, research, and organizations under USD 2M annual revenue and USD 2M total funding). Pulling the model prints this notice and implies acceptance.
