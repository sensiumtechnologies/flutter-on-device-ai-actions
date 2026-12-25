"""Shared helpers: turn one mobile-actions sample into a prompt and completion."""
import json


def load_samples(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def match_runtime(text):
    """Make training text identical to what LiteRT-LM renders on the phone.

    For a parameter with no enum, the chat template writes ",enum:[]" when Python
    renders it, but not when the phone runtime does. A model trained with that
    extra text can do worse on the phone than in Python.
    """
    return text.replace(",enum:[]", "")


def to_prompt_completion(sample, tokenizer):
    """Same idea as Google's FunctionGemma notebook: train only on the reply."""
    messages, tools = sample["messages"], sample["tools"]
    full = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=False
    )
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tools=tools, tokenize=False, add_generation_prompt=True
    )
    full, prompt = match_runtime(full), match_runtime(prompt)
    if not full.startswith(prompt):
        raise ValueError("Chat template does not extend the prompt")
    return {"prompt": prompt, "completion": full[len(prompt):]}
