"""
Shared constants for CS 349E Assignment 2.

Imported by both `system/` and `scripts/`. 
"""

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

MODEL_NAME = "Qwen/Qwen3-8B"
MODEL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"

# Qwen3-8B architecture. These are the numbers you computed in Assignment 1.
NUM_LAYERS = 36
NUM_KV_HEADS = 8          # GQA: 4 query heads share each KV head
HEAD_DIM = 128
VOCAB_SIZE = 151936

# ---------------------------------------------------------------------------
# Workloads and their SLOs
# ---------------------------------------------------------------------------

# Every request in a trace has the same prompt_len and output_len.
#
# p50_prefill_s      one prefill at the trace's prompt length, at zero load
# p50_decode_step_s  one decode step with a single request in the batch
# ttft_slo_s         TTFT_MULT x p50_prefill_s
# tpot_slo_s         TPOT_MULT x p50_decode_step_s
# max_decode_slots   decode batch cap per GPU (see MAX_DECODE_SLOTS below)
#
# Measured once by the course staff on an A100-SXM4-40GB.
TTFT_MULT = 3.0
TPOT_MULT = 2.0

TRACES = {
    "chat": {
        "prompt_len": 722, "output_len": 185,
        "p50_prefill_s": 0.0678, "p50_decode_step_s": 0.0486,
        "ttft_slo_s": 0.2034, "tpot_slo_s": 0.0972,
        "max_decode_slots": 96,
    },
    "summarize": {
        "prompt_len": 1651, "output_len": 90,
        "p50_prefill_s": 0.1413, "p50_decode_step_s": 0.0484,
        "ttft_slo_s": 0.4239, "tpot_slo_s": 0.0968,
        "max_decode_slots": 48,
    },
    "extract": {
        "prompt_len": 4000, "output_len": 25,
        "p50_prefill_s": 0.3622, "p50_decode_step_s": 0.0487,
        "ttft_slo_s": 1.0865, "tpot_slo_s": 0.0973,
        "max_decode_slots": 24,
    },
}


# MAX_DECODE_SLOTS is the fallback for a trace outside TRACES. Use the same
# --max-slots for both arms of any comparison.
MAX_DECODE_SLOTS = 24

# Maximum number of packed KV payloads a prefill worker holds while their
# sends wait for the decode side to post a receive. Below the cap, a prefill
# worker keeps prefilling even when decode has fallen behind; at the cap it
# waits before starting its next prefill. 
MAX_PENDING_SENDS = 16

# Hard ceiling on prompt_len + output_len for any single request, enforced by
# DecodeBatch.admit(). A deployment choice with headroom over the longest
# trace (extract, 4025), not a model limit.
MAX_SEQ_LEN = 8192

# ---------------------------------------------------------------------------
# Control plane
# ---------------------------------------------------------------------------

CONTROLLER_HOST = "127.0.0.1"
CONTROLLER_PORT = 29610          
SOCKET_TIMEOUT_S = 300.0

RESULTS_DIR = "results"
