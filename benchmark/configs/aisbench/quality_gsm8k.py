"""AISBench GSM8K 0-shot CoT quality config (legacy / aiperf-aligned).

AISBench's native default is 4-shot CoT (``gsm8k_gen``); see
``quality_gsm8k_4shot.py``.  This file is kept only for runs that must stay
comparable with the historical aiperf ``QUALITY_N_SHOTS=0`` baseline.
AISBench does not ship a 5-shot GSM8K config.
"""

from mmengine.config import read_base

from benchlib.loadgen.ais_bench_model import SGLangAPIChat

with read_base():
    from ais_bench.benchmark.configs.summarizers.example import summarizer
    from ais_bench.benchmark.configs.datasets.gsm8k.gsm8k_gen_0_shot_cot_chat_prompt import (
        gsm8k_datasets,
    )

datasets = [dict(gsm8k_datasets[0], path="data/gsm8k")]

models = [
    dict(
        attr="service",
        type=SGLangAPIChat,
        abbr="sglang-quality",
        path="",
        model="",
        stream=False,
        request_rate=0,
        use_timestamp=False,
        retry=2,
        api_key="",
        host_ip="127.0.0.1",
        host_port=18333,
        url="",
        max_out_len=1024,
        batch_size=1,
        trust_remote_code=False,
        generation_kwargs=dict(
            temperature=0,
            top_k=1,
            ignore_eos=False,
        ),
    )
]

work_dir = "outputs"
