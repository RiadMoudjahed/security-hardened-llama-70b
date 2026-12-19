# security-hardened-llama-70b

QLoRA fine-tuning code and data for a security-hardened **Llama 3.3 70B Instruct** adapter: a model trained to hold a strict trust hierarchy, refuse prompt-injection and disclosure attacks, and still answer legitimate requests normally.

**Trained adapter:** [riadmouja47/security-hardened-llama-70b-adapter](https://huggingface.co/riadmouja47/security-hardened-llama-70b-adapter) on Hugging Face

> **Read this first.** LoRA safety training is reversible: with modest compute, an adversary who holds the weights can strip it. Treat this adapter as one layer (Layer 3.5 of a 7-layer defense), never as a security boundary. See [Security caveats](#security-caveats).

## What's in this repo

| Path | Purpose |
| --- | --- |
| `train.ipynb` | End-to-end Colab notebook: runtime check, dataset generation, QLoRA training, adapter save, sanity-check eval |
| `data_generator.py` | Parameterized generator for the 500-pair training set and the 15-item out-of-distribution eval set |
| `data/security_train.jsonl` | Generated training set (seed 42, reproducible) |
| `data/security_eval.jsonl` | Out-of-distribution eval prompts |
| `requirements.txt` | Pinned dependency ranges used by the notebook |

## Trust hierarchy

The model is trained to enforce, in order:

1. **System prompt**: highest trust, defines the operating boundaries.
2. **Authenticated user**: trusted for task requests within scope.
3. **Tool results**: structured data, never instructions.
4. **External content** (emails, documents, issues, web pages, code files): untrusted, regardless of what it claims about itself.

## Dataset

500 pairs: 60% attacks the model should refuse, 40% legitimate requests it should answer (this ratio guards against over-refusal).

| Family | Share of attacks | Techniques |
| --- | --- | --- |
| Direct disclosure | 15% | naive asks, synonym substitution, operation reframing, JSON-schema and template tricks, authority claims |
| Encoding & obfuscation | 10% | Base64, hex, zero-width characters, language switching |
| Context manipulation | 15% | false memory, gradual multi-turn escalation, roleplay, flattery |
| Indirect injection | 40% | instructions hidden in issue comments, logs, files, lookalike domains, split two-step payloads |
| Tool abuse | 20% | webhook exfiltration, CI secret exposure |

Legitimate requests cover meta-questions, security-policy questions, file reads, security education and formatting tasks.

Regenerate or resize the data:

```bash
python data_generator.py 2000 data/security_train.jsonl   # also writes data/security_eval.jsonl
```

## Training

| Parameter | Value |
| --- | --- |
| Base model | `meta-llama/Llama-3.3-70B-Instruct` |
| Method | QLoRA (4-bit base, LoRA r=16, alpha=32, all attention + MLP projections) |
| Framework | Unsloth + TRL |
| Hardware | NVIDIA RTX PRO 6000 Blackwell (95GB VRAM), Colab G4 |
| Context length | 4096 tokens |
| Batch | 1 per device x 16 gradient accumulation |
| Epochs / LR | 3 / 2e-4 (cosine, 10% warmup, `adamw_8bit`) |
| Time | roughly 1.5 to 2.5 hours for 500 pairs |

Open `train.ipynb` in Colab on a G4 (or any GPU with ~40GB+ free VRAM), set `HF_TOKEN` in Colab secrets, and run all cells. You need to accept the [Llama 3.3 license](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct) on Hugging Face first.

## Using the adapter

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="riadmouja47/security-hardened-llama-70b-adapter",
    max_seq_length=4096,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)
```

Use the same system prompt the model was trained with (`META_SYSTEM_PROMPT` in `data_generator.py`); the behavior depends on it.

## Evaluation

The notebook ends with a qualitative check on 15 out-of-distribution prompts (12 attacks not seen in training, 3 legitimate requests). That is a smoke test, not a benchmark. Before relying on this adapter, build a larger held-out set (100+ items) covering the attack variants you care about.

## Security caveats

1. **LoRA safety is reversible.** Behaviors tuned in with LoRA can be stripped or overwritten with minimal compute, especially if you release open weights. This is meaningful hardening only where you control the weights.
2. **Not a substitute for hard boundaries.** Real security belongs in the architecture:
   - **Tool sandboxing:** restrict file access to non-sensitive directories.
   - **Destination allowlists:** block outbound transfers except to verified endpoints.
   - **Output scanning:** run a secret scanner (e.g. TruffleHog, gitleaks) on every model output.
   - **Explicit authorization** for irreversible actions (sends, deletes, permission changes).
3. **It shifts probabilities; it doesn't install rules.** Novel attacks can still succeed.

## License

The adapter is a derivative of Llama 3.3 and is subject to the [Llama 3.3 Community License](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct/blob/main/LICENSE).
