# Log for selected MoE expert
Here's the README file for this challenge. I have been using linux server at work but never set up environment on my own Macbook. Setting up environment on my Macbook with CPU only and model downloading took lots of time...
Unfortunately, my laptop stuck at generating outputs from LLM. So I couldn't output the logging JASONL. I will attach a screenshot of my terminal output, showing where the code stuck.

## Where hooked
Logger should be launched at the end of layer.py when 'self.layer_name', 'topk_weights' and 'topk_ids' is given.

## Command to run
Should run 'run_generate.py' twice, first without logging and the second run with logging. As I'm using a Macbook, I could only run with CPU.

'''
export VLLM_TARGET_DEVICE=cpu
export VLLM_BUILD_WITH_CUDA=0

python make_prompts.py

python run_generate.py

export VLLM_LOG_MOE=moe_routes.jsonl
export VLLM_LOG_MOE_LAYER=0

python run_generate.py
python plot_moe_hist.py
'''

## 