# The language model

`Qwen3-4B-Instruct-2507-Q4_K_M.gguf` (2.5 GB), cut in two because GitHub does not take files over 2 GB.
It is kept on this branch so that pulling the code on `main` stays small.

On `main`, run `scripts\get_llm.ps1`: it fetches both parts, joins them, checks them against `SHA256SUMS` and puts the
file into `models\llm\`.

Made by the Qwen team (Alibaba Cloud), converted to GGUF by
[Unsloth](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF). Unchanged apart from the split. Licence:
Apache-2.0, see `LICENSE`.
