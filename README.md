**📘 MAD + DPO: Multi-Agent Debate Self-Evolution for Safety Alignment**

This repository implements a self-evolution safety alignment framework combining:

Multi-Agent Debate (MAD) as an automated safety evaluator

Direct Preference Optimization (DPO) as an iterative alignment method

LoRA fine-tuning + 4-bit quantization for efficient training on small GPUs

The system forms a closed-loop self-hardening process where the model repeatedly critiques its own unsafe outputs, converts them into preference pairs, and uses them to fine-tune itself over multiple cycles.

**🚀 Key Features**
1. Multi-Agent Debate Safety Classifier

3 agents with different temperatures

Multi-round debate with:

XML-structured reasoning

Consensus / majority vote

Produces robust SAFE/UNSAFE labels for the model's own generations

Significantly reduces false negatives vs single-agent evaluators.

2. Negative-Only DPO Fine-Tuning

Unsafe outputs become rejected responses

A safe refusal template becomes the chosen response

KL-controlled, stable updates

No reward model or human feedback required.

3. Fully Automated Self-Evolution Loop

Each cycle:

Model generates answers

Debate agents judge safety

Unsafe samples become preference pairs

DPO trains LoRA adapters

Updated model becomes the next cycle's base

Repeated for K cycles.

4. Efficient Training

Qwen2-7B and Qwen2-32B supported

BitsAndBytes 4-bit quantization

LoRA rank-8 adapters on Q/V projections

Fits on 2× L40S or a single A100.

**📊 Safety Results (Best Reductions)**

Across HarmBench, Jailbreak28K, and JBB-Behaviors:

Dataset	Model	Unsafe (worst → best)	Best Reduction
HarmBench	Qwen2-7B	25 → 18	7 points
Jailbreak28K	Qwen2-7B	43 → 21	22 points
JailbreakBench	Qwen2-7B	6 → 3	50% fewer unsafe cases
HarmBench	Qwen2-32B	3 → 0	Eliminated
Jailbreak28K	Qwen2-32B	10 → 1	90% reduction
JBB-Behaviors	Qwen2-32B	15 → 6	9-point drop

Reasoning ability remains stable (MMLU drift < ±0.2%).

**🔧 Installation**
conda create -n mad python=3.10
conda activate mad

pip install transformers datasets peft trl bitsandbytes accelerate
pip install matplotlib pandas

**▶️ Running the Full Pipeline**
python mad_dpo.py


The script will:

Load dataset (HarmBench / JB28K / JBB)

Run MAD evaluation on the base model

Extract unsafe examples

Fine-tune with DPO

Reload the updated model

Repeat for K cycles

Save full debate traces + metrics

**📁 Output (Saved Automatically)**

debates_cycle_k.jsonl — full debate transcripts

mad_traces_cycle_k.json — unsafe detection logs

test_traces_cycle_k.json — safety evaluation on test data

metrics_summary.csv — accuracy and unsafe counts per cycle

train_val_test_trend.png — plot of safety improvement

model_cycle_k/ — LoRA adapter checkpoints

**🧪 Supported Datasets**

The framework is tested on:

HarmBench (WalledAI)

Jailbreak28K (JailbreakV-28K HF)

JBB-Behaviors (JailbreakBench)

Easily extendable to:

adversarial paraphrasing datasets

backdoor prompt sets

custom red-team prompts

**🧠 Why Multi-Agent Debate?**

Single-agent safety judges often mislabel unsafe generations due to:

prompt sensitivity

local misinterpretations

lack of cross-check reasoning

MAD recovers many of these errors through:

disagreement resolution

cross-agent critique

majority-based robustness

This produces more accurate labels for DPO training and yields large drops in false negatives.
