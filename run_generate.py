from vllm import LLM, SamplingParams
import os
os.environ["VLLM_DEVICE"] = "cpu"
os.environ["VLLM_ENGINE_CORE"] = "0"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import os, json, time, random


def main():

    random.seed(1234)

    prompts = open("prompts.txt").read().split("\n\n---\n\n")

    sp = SamplingParams(temperature=0.0, max_tokens=128)

    llm = LLM(model="Qwen/Qwen1.5-MoE-A2.7B-Chat", max_model_len=256, enforce_eager=True)  # keep it small

    t0 = time.time()

    outs = llm.generate(prompts, sp)

    t1 = time.time()

    # Required timing artifact:
    if os.getenv("VLLM_LOG_MOE"):
        json.dump({"log": {"wall_time_sec": t1 - t0,

                            "tokens_generated": sum(len(o.outputs[0].token_ids) for o in outs)}},

                open("timing.json","w"))
    else:
        json.dump({"no_log": {"wall_time_sec": t1 - t0,

                            "tokens_generated": sum(len(o.outputs[0].token_ids) for o in outs)}},

                open("timing.json","w"))


if __name__ == "__main__":
    main()
