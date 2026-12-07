"""AISBench performance config for SGLang with spec-decode details.

The harness passes ``--path/--model-name/--host-ip/--host-port`` plus the
length/concurrency/warmup overrides on the command line.  This file only fixes
the SGLang-aware model class and the synthetic token-id dataset.
"""

from mmengine.config import read_base

from benchlib.loadgen.ais_bench_dataset import SeededSyntheticDataset
from benchlib.loadgen.ais_bench_model import SGLangAPIChat

with read_base():
    from ais_bench.benchmark.configs.summarizers.perf.default_perf import summarizer
    from ais_bench.benchmark.configs.datasets.synthetic.synthetic_gen_tokenid import (
        synthetic_datasets,
    )

datasets = [
    dict(
        synthetic_datasets[0],
        abbr="synthetic",
        type=SeededSyntheticDataset,
    )
]

models = [
    dict(
        attr="service",
        type=SGLangAPIChat,
        abbr="sglang-perf",
        path="",
        model="",
        stream=True,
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
            temperature=0.01,
            ignore_eos=True,
            return_spec_tokens_details=True,
        ),
    )
]

work_dir = "outputs"
