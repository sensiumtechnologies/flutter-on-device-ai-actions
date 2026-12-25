"""Make a tiny model and sample data, so the whole pipeline can be tested on a
laptop CPU with no download, no GPU and no Hugging Face account.

The model has the same architecture type as FunctionGemma (Gemma 3 text) and uses
its chat template, but starts from random weights. It is for testing only.
"""
import argparse
import itertools
import json
import random
import urllib.request
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, normalizers, trainers
from transformers import (
    Gemma3ForCausalLM, Gemma3TextConfig, PreTrainedTokenizerFast, set_seed)

TEMPLATE_URL = (
    "https://raw.githubusercontent.com/google-ai-edge/LiteRT-LM/d3bcc69cbb3f/"
    "runtime/components/testdata/google-function-gemma-hf.jinja"
)
SPECIAL = [
    "<pad>", "<eos>", "<bos>", "<unk>", "<start_of_turn>", "<end_of_turn>",
    "<start_function_declaration>", "<end_function_declaration>",
    "<start_function_call>", "<end_function_call>",
    "<start_function_response>", "<end_function_response>", "<escape>",
]


def tool(name, description, **props):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {
            "type": "OBJECT",
            "properties": {k: {"type": "STRING", "description": v} for k, v in props.items()},
            "required": list(props),
        }}}


TOOLS = [
    tool("turn_on_flashlight", "Turns the flashlight on."),
    tool("turn_off_flashlight", "Turns the flashlight off."),
    tool("open_wifi_settings", "Opens the Wi-Fi settings."),
    tool("show_map", "Shows a place on the map.", query="The place to show."),
]
PHRASES = {
    "turn_on_flashlight": ["Turn on the flashlight", "Switch on the torch", "Flashlight on",
                           "I need some light", "Enable the flashlight", "Torch on"],
    "turn_off_flashlight": ["Turn off the flashlight", "Switch off the torch", "Flashlight off",
                            "Stop the light", "Disable the flashlight", "Torch off"],
    "open_wifi_settings": ["Open wifi settings", "Show the wifi settings", "Take me to wifi settings",
                           "I want to change my wifi", "Go to wifi settings", "Wifi settings"],
}
PLACES = ["Mumbai", "Pune", "Delhi", "Chennai", "Goa", "Jaipur", "Nagpur", "Kochi", "Surat", "Thane"]
MAP = ["Show {} on the map", "Where is {}", "Find {} on the map", "Open a map of {}"]
WRAP = ["{}", "{} please", "Please {}", "Hey, {}", "Can you {}", "{} now", "{} for me", "Quickly {}"]
SYSTEM = "You are a model that can do function calling with the following functions"


def samples():
    pairs = [(p, n, {}) for n, ps in PHRASES.items() for p in ps]
    pairs += [(m.format(c), "show_map", {"query": c}) for m, c in itertools.product(MAP, PLACES)]
    out = []
    for (text, name, args), wrap in itertools.product(pairs, WRAP):
        out.append({"tools": TOOLS, "messages": [
            {"role": "developer", "content": SYSTEM},
            {"role": "user", "content": wrap.format(text)},
            {"role": "assistant", "tool_calls": [
                {"type": "function", "function": {"name": name, "arguments": args}}]},
        ]})
    random.Random(7).shuffle(out)
    cut = len(out) * 9 // 10
    for i, s in enumerate(out):
        s["metadata"] = "train" if i < cut else "eval"
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="tiny-base")
    p.add_argument("--data", default="tiny-data.jsonl")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    set_seed(a.seed)  # same start every time, so the test is repeatable
    data = samples()
    Path(a.data).write_text("".join(json.dumps(s) + "\n" for s in data), encoding="utf-8")
    template = urllib.request.urlopen(TEMPLATE_URL, timeout=30).read().decode()

    tk = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=False, fuse_unk=True))
    tk.normalizer = normalizers.Replace(" ", "\u2581")
    tk.decoder = decoders.Sequence([decoders.Replace("\u2581", " "), decoders.Fuse()])
    text = [json.dumps(s, ensure_ascii=False) for s in data]
    alphabet = [chr(c) for c in range(32, 127)] + ["\n", "\u2581"]
    tk.train_from_iterator(text, trainers.BpeTrainer(
        vocab_size=1024, special_tokens=SPECIAL, initial_alphabet=alphabet, max_token_length=16))
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>",
        unk_token="<unk>", additional_special_tokens=SPECIAL[4:], chat_template=template)

    turn_end = tok.convert_tokens_to_ids("<end_of_turn>")
    response = tok.convert_tokens_to_ids("<start_function_response>")
    model = Gemma3ForCausalLM(Gemma3TextConfig(
        vocab_size=len(tok), hidden_size=128, intermediate_size=512, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=1, head_dim=32, query_pre_attn_scalar=32,
        max_position_embeddings=2048, sliding_window=512,
        pad_token_id=0, eos_token_id=1, bos_token_id=2))
    model.generation_config.eos_token_id = [1, turn_end, response]
    model.save_pretrained(a.model_dir)
    tok.save_pretrained(a.model_dir)
    print(f"{a.model_dir}: {model.num_parameters():,} parameters, {len(data)} samples")


if __name__ == "__main__":
    main()
