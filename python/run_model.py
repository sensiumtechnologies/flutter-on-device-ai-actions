"""Check the converted .litertlm file on your computer before you put it in the app.

    python run_model.py out/model.litertlm --data data.jsonl --prompt "Turn on the flashlight"
    python run_model.py out/model.litertlm --data data.jsonl --eval 50
"""
import argparse

import litert_lm

from common import load_samples


class JsonTool(litert_lm.Tool):
    """Wraps one tool description from the dataset."""

    def __init__(self, description):
        self.description = description

    def get_tool_description(self):
        return self.description

    def execute(self, param):
        raise RuntimeError("This demo only prints the call")


def ask(engine, tools, system, text):
    with engine.create_conversation(
        tools=[JsonTool(t) for t in tools],
        messages=[{"role": "developer", "content": system}],
        automatic_tool_calling=False,
        sampler_config=litert_lm.SamplerConfig(top_k=1),
        max_output_tokens=128,
    ) as chat:
        return chat.send_message(text)


def calls_in(reply):
    return [(c["function"]["name"], c["function"].get("arguments") or {})
            for c in reply.get("tool_calls", [])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--prompt", nargs="*", default=[])
    p.add_argument("--data", required=True, help="a .jsonl in mobile-actions format; supplies the tools")
    p.add_argument("--eval", type=int, default=0, help="score this many held-out samples")
    p.add_argument("--min-accuracy", type=float, default=0)
    a = p.parse_args()

    data = load_samples(a.data)
    system = data[0]["messages"][0]["content"]
    with litert_lm.Engine(a.model, backend=litert_lm.Backend.CPU, max_num_tokens=1024) as engine:
        for text in a.prompt:
            reply = ask(engine, data[0]["tools"], system, text)
            print(f"{text!r} -> {calls_in(reply) or reply}")
        if a.eval:
            held_out = [s for s in data if s["metadata"] == "eval"][: a.eval]
            good = 0
            for s in held_out:
                user = s["messages"][1]["content"]
                want = [(c["function"]["name"], c["function"].get("arguments") or {})
                        for c in s["messages"][-1].get("tool_calls", [])]
                try:
                    got = calls_in(ask(engine, s["tools"], s["messages"][0]["content"], user))
                except RuntimeError as e:  # the model wrote a call that cannot be parsed
                    got = f"unreadable call ({str(e)[:60]}...)"
                good += got == want
                if got != want:
                    print(f"  wrong: {user!r} wanted {want} got {got}")
            score = good / len(held_out)
            print(f"Correct: {good}/{len(held_out)} = {score:.0%}")
            if score < a.min_accuracy:
                raise SystemExit("Accuracy is too low")


if __name__ == "__main__":
    main()
