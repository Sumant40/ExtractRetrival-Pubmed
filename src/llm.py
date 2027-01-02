import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

FINAL = "<|channel|>final<|message|>"


class LLM:
    def __init__(self, model_dir: str):
        if not torch.cuda.is_available():
            raise RuntimeError("No GPU visible: check the Kaggle accelerator")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype="auto", device_map="auto").eval()
        config = getattr(getattr(self.model, "hf_quantizer", None),
                         "quantization_config", None)
        if getattr(config, "dequantize", False):
            raise RuntimeError("MXFP4 fell back to bf16: check triton and kernels")

    @torch.inference_mode()
    def chat(self, prompt: str, max_new_tokens: int = 2048) -> str:
        enc = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True,
            return_dict=True, return_tensors="pt", reasoning_effort="low",
        ).to(self.model.device)
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens,
                                  do_sample=False)
        ids = out[0, enc["input_ids"].shape[1]:]
        raw = self.tok.decode(ids, skip_special_tokens=False)
        if FINAL in raw:  # drop the reasoning channel
            return raw.split(FINAL)[-1].split("<|return|>")[0].strip()
        if "<|channel|>" in raw:  # cut off before the final answer
            return ""
        return self.tok.decode(ids, skip_special_tokens=True).strip()