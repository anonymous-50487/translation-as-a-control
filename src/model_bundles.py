import importlib.util
import json
import os
import time
from pathlib import Path

import torch
import transformers
import yaml

from model_data_paths import language_mapping

MAX_NEW_TOKENS = 256
MAX_NEW_TOKENS_REASONING_MODEL = 32768

class ModelBundle:
    def __init__(self, model_path: str, input_language: str):
        self.model_path = model_path
        self.model_name = None
        self.input_language = input_language
        self.encoder = None

    def format_user_prompt(self, input_text: str):
        return self.user_prompt.format(
            text=input_text,
            language=language_mapping.get(self.input_language, self.input_language),
        )
    
    def predict_and_parse(self, input_text: str, **kwargs):
        label, confidence, explanation, raw_output = None, None, None, None
        return label, confidence, explanation, raw_output
    
class ModelBundleRoBERTa(ModelBundle):
    def __init__(self, model_path: str, input_language: str):
        super().__init__(model_path, input_language)
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.model_name = "roberta-base"
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.encoder = True
    
    def predict_and_parse(self, input_text: str, return_hidden_states: bool = False):
        self.model.eval()
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_NEW_TOKENS,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            output = self.model(**inputs, output_hidden_states=return_hidden_states)
            logits = output.logits
            probs = torch.nn.functional.softmax(logits, dim=-1).squeeze(0)

        best_idx = int(torch.argmax(probs).item())
        label = str(self.model.config.id2label.get(best_idx, best_idx))
        confidence = round(float(probs[best_idx].item()), 4)

        if return_hidden_states:
            hidden_state = output.hidden_states
            return label, confidence, "", hidden_state, None
        return label, confidence, "", ""
    
class ModelBundleClosedSource(ModelBundle):
    def __init__(self, model_path: str, prompt_path: str, output_format_path: str | None, input_language: str, **kwargs):
        super().__init__(model_path, input_language)
        self.model_path = model_path
        self.model_name = model_path
        self.client = None
        self.system_prompt, self.user_prompt = self.load_prompts(prompt_path)
        self.response_format = self.load_output_format(output_format_path) if output_format_path else None
        self.encoder = None

    def parse_json_safely(self, s: str):
        try:
            return json.loads(s)
        except Exception:
            import re
            matches = re.findall(r"\{[\s\S]*\}", s)
            for m in matches:
                try:
                    return json.loads(m)
                except Exception:
                    continue
            return {"raw": s}

    def extract_tool_output(self, message):
        for block in getattr(message, "content", []):
            if getattr(block, "type", "") == "tool_use":
                return getattr(block, "input", None)
        texts = []
        for block in getattr(message, "content", []):
            if getattr(block, "type", "") == "text":
                texts.append(getattr(block, "text", ""))
        return self.parse_json_safely("".join(texts)) if texts else None
    
    @staticmethod
    def load_prompts(file_path: str):
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Prompt file not found: {file_path}")

        if path.suffix == ".json":
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        elif path.suffix in [".yaml", ".yml"]:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        else:
            raise ValueError("Unsupported file format. Use .json or .yaml")

        sys_prompt = data.get("system", "You are an expert annotator.")
        user_prompt = data["user"] 
        return sys_prompt, user_prompt
    
    def load_output_format(self, output_format_path: str):
        path = Path(output_format_path)
        if not path.exists():
            raise FileNotFoundError(f"Output format file not found: {output_format_path}")

        if path.suffix == ".py":
            module_name = f"output_format_{path.stem}"
            spec = importlib.util.spec_from_file_location(module_name, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not load output format module: {output_format_path}")

            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            for attribute_name in ("output", "response_format", "OUTPUT_FORMAT"):
                if hasattr(module, attribute_name):
                    return getattr(module, attribute_name)

            raise AttributeError(
                "Python output format file must define one of: output, response_format, OUTPUT_FORMAT"
            )

        raise ValueError("Unsupported file format. Use .py.")
    
class ModelBundleOpenAI(ModelBundleClosedSource):
    def __init__(self, model_path: str, prompt_path: str, output_format_path: str, input_language: str, **kwargs):
        super().__init__(model_path, prompt_path, output_format_path, input_language)
        from openai import OpenAI
        self.client = OpenAI(api_key=kwargs.get("api_key"))

    def predict_and_parse(self, input_text: str, max_retries: int = 3, retry_delay: float = 1.0):
        prompt = self.format_user_prompt(input_text)
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_path,
                    seed=42,
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    response_format=self.response_format,
                    max_completion_tokens=MAX_NEW_TOKENS,
                )
                content = response.choices[0].message.content
                try:
                    if not content or not content.strip():
                        raise ValueError("OpenAI returned an empty response")
                    data = json.loads(content)
                except (json.JSONDecodeError, ValueError) as parse_error:
                    if attempt < max_retries - 1:
                        print(f"Retrying ({attempt+1}/{max_retries}) after response parsing error: {parse_error}")
                        time.sleep(retry_delay)
                        continue
                    return (
                        False,
                        None,
                        f"OpenAI response parsing failed after {max_retries} attempts; defaulted to False: {parse_error}",
                        {
                            "contains_moralization": False,
                            "raw_output": content,
                            "finish_reason": response.choices[0].finish_reason,
                        },
                    )
                return (data.get("contains_moralization", False),
                        None,
                        data.get("reasoning", ""),
                        data)
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Retrying ({attempt+1}/{max_retries}) after error: {e}")
                    time.sleep(retry_delay)
                else:
                    raise

class ModelBundleAnthropic(ModelBundleClosedSource):
    def __init__(self, model_path: str, prompt_path: str, output_format_path: str, input_language: str, **kwargs):
        super().__init__(model_path, prompt_path, output_format_path, input_language)
        import anthropic
        self.client = anthropic.Anthropic(api_key=kwargs.get("api_key"))

    def predict_and_parse(self, input_text: str, max_retries: int = 3, retry_delay: float = 1.0):
        prompt = self.format_user_prompt(input_text)
        for attempt in range(max_retries):
            try:
                response = self.client.messages.create(
                    model=self.model_name,
                    max_tokens=MAX_NEW_TOKENS,
                    system=self.system_prompt,
                    messages=[{"role": "user", "content": prompt}],
                    tools=[self.response_format],
                    tool_choice={"type": "tool", "name": "MoralizationOutput"}
                )
                data = self.extract_tool_output(response)
                return (data.get("contains_moralization", None),
                        None,
                        data.get("reasoning", ""),
                        data)
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Retrying ({attempt+1}/{max_retries}) after error: {e}")
                    time.sleep(retry_delay)
                else:
                    raise

class ModelBundleJEV(ModelBundleClosedSource):
    # from typesafe_sdk import Choice, Noul, Score  # module-level import broke every model without typesafe_sdk; imported lazily below
    def __init__(self, model_path: str, prompt_path: str, output_format_path: str, input_language: str, **kwargs):
            super().__init__(model_path, prompt_path, output_format_path, input_language)
            from typesafe_sdk import TypeSafeClient
            self.client = TypeSafeClient(model=model_path, api_key=kwargs.get("api_key"))

    def predict_and_parse(self, input_text):
        from typesafe_sdk import Noul

        prompt = self.format_user_prompt(input_text)
        response = self.client.system_one(
                state=prompt,
                questions={
                    "contains_moralization": Noul(
                        instructions="<text> contains a moralization",
                    ),
                },
            )

        probability = response.nouls["contains_moralization"].noul
        confidence = max(probability, 1 - probability)
        label = probability >= 0.5
        

        return label, confidence, "", probability
    

class ModelBundleOpenSourceHFAPI(ModelBundleClosedSource):
    def __init__(self, model_path: str, prompt_path: str, input_language: str, output_format_path: str | None = None, **kwargs):
        super().__init__(
            model_path=model_path,
            prompt_path=prompt_path,
            output_format_path=output_format_path,
            input_language=input_language,
        )
        self.response_format = self._normalize_response_format(self.response_format)
        from huggingface_hub import InferenceClient
        self.client = InferenceClient(api_key=kwargs.get("api_key") or os.environ["HF_TOKEN"])

    @staticmethod
    def _normalize_response_format(response_format):
        if not isinstance(response_format, dict):
            return response_format

        normalized = dict(response_format)
        json_schema = normalized.get("json_schema")
        if isinstance(json_schema, dict) and "strict" in normalized:
            json_schema = dict(json_schema)
            json_schema.setdefault("strict", normalized.pop("strict"))
            normalized["json_schema"] = json_schema
        return normalized

    @staticmethod
    def _get_value(value, key, default=None):
        result = getattr(value, key, None)
        if result is None and isinstance(value, dict):
            result = value.get(key, default)
        return default if result is None else result

    @staticmethod
    def _extract_text(content):
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for block in content:
                text = ModelBundleOpenSourceHFAPI._get_value(block, "text", "")
                if text:
                    parts.append(text)
            return "".join(parts).strip()
        return ""

    def predict_and_parse(self, input_text: str):
        prompt = self.format_user_prompt(input_text)
        is_qwen_deepinfra = (
            self.model_path.startswith("Qwen/")
            and self.model_path.endswith(":deepinfra")
        )
        is_gpt_oss_deepinfra = (
                    self.model_path.startswith("openai/")
                    and self.model_path.endswith(":deepinfra")
                )
        is_llama_moe_deepinfra = (
                    self.model_path.startswith("meta-llama/")
                    and self.model_path.endswith(":deepinfra")
                )
        request = {
            "model": self.model_path,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": MAX_NEW_TOKENS_REASONING_MODEL if (is_qwen_deepinfra or is_gpt_oss_deepinfra or is_llama_moe_deepinfra) else MAX_NEW_TOKENS,
            "temperature": 0,
            "response_format": self.response_format,
        }
        if is_qwen_deepinfra:
            request["extra_body"] = {
                "chat_template_kwargs": {
                    "enable_thinking": False,
                },
            }

        response = self.client.chat.completions.create(
            **request,
        )

        choice = response.choices[0]
        message = self._get_value(choice, "message", {})
        generated_text = self._extract_text(self._get_value(message, "content", ""))
        label = False
        parsed_response = self.parse_json_safely(generated_text) if generated_text else {}
        if isinstance(parsed_response, dict) and isinstance(
            parsed_response.get("contains_moralization"), bool
        ):
            label = parsed_response["contains_moralization"]
        else:
            import re
            labels = re.findall(r"\b(true|false)\b", generated_text.lower())
            if labels:
                label = labels[-1] == "true"

        return label, None, generated_text, {
            "contains_moralization": label,
            "raw_output": generated_text,
        }

class ModelBundleOpenSource(ModelBundle):
    def __init__(self, model_path: str, prompt_path: str, input_language: str, generation_mode: str = "logit", output_parse_format: str = "auto"):
        super().__init__(model_path, input_language)
        self.system_prompt, self.user_prompt = self.load_prompts(prompt_path)
        self.encoder = False
        self.generation_mode = generation_mode
        self.output_parse_format = output_parse_format
        self.model = transformers.AutoModelForCausalLM.from_pretrained(self.model_path, torch_dtype="auto", device_map="auto")

        self.tokenizer = transformers.AutoTokenizer.from_pretrained(self.model_path)

        self.model.eval()
    
    @staticmethod
    def load_prompts(file_path: str):
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Prompt file not found: {file_path}")

        if path.suffix == ".json":
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        elif path.suffix in [".yaml", ".yml"]:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        else:
            raise ValueError("Unsupported file format. Use .json or .yaml")

        sys_prompt = data.get("system", "You are an expert annotator.")
        user_prompt = data["user"]
        return sys_prompt, user_prompt

    def parse_output(self, output_text: str, output_parse_format: str | None = None):
        import json
        import re

        out_stripped = output_text.strip()
        parse_mode = (output_parse_format or self.output_parse_format or "auto").lower()

        label = False
        reason = ""

        def parse_simple_label(text: str):
            lower = text.lower()
            if lower in {"true", "t", "yes", "y"}:
                return True, ""
            if lower in {"false", "f", "no", "n"}:
                return False, ""

            true_count = len(re.findall(r"\btrue\b", lower))
            false_count = len(re.findall(r"\bfalse\b", lower))
            if true_count > false_count:
                return True, ""
            if false_count > true_count:
                return False, ""
            return False, ""

        if parse_mode in {"json", "auto"}:
            try:
                match = re.search(r"\{.*\}", out_stripped, re.DOTALL)
                if match:
                    data = json.loads(match.group())
                    value = data.get("contains_moralization", False)
                    if isinstance(value, bool):
                        label = value
                    elif isinstance(value, str):
                        label = value.lower() == "true"
                    reason = data.get("reasoning", "")
                    return label, reason
            except Exception:
                pass

        if parse_mode in {"simple", "auto"}:
            label, _ = parse_simple_label(out_stripped)
            reason = output_text
            return label, reason

        return label, reason

    def score_candidate(self, inputs, candidate_text: str):
        candidate_ids = self.tokenizer(candidate_text, add_special_tokens=False).input_ids
        if not candidate_ids:
            raise ValueError(f"Could not tokenize candidate text: {candidate_text}")

        candidate_tensor = torch.tensor([candidate_ids], device=self.model.device)
        full_input_ids = torch.cat([inputs.input_ids, candidate_tensor], dim=1)
        full_attention_mask = torch.cat(
            [
                inputs.attention_mask,
               torch.ones((1, candidate_tensor.shape[1]), device=self.model.device, dtype=inputs.attention_mask.dtype),
            ],
            dim=1,
        )

        with torch.no_grad():
            outputs = self.model(
                input_ids=full_input_ids,
                attention_mask=full_attention_mask,
            )

        prompt_length = inputs.input_ids.shape[1]
        candidate_logits = outputs.logits[:, prompt_length - 1 : prompt_length - 1 + candidate_tensor.shape[1], :]
        candidate_log_probs = torch.nn.functional.log_softmax(candidate_logits, dim=-1)
        token_log_probs = candidate_log_probs.gather(2, candidate_tensor.unsqueeze(-1)).squeeze(-1)
        return float(token_log_probs.sum().item())

    def predict(self, input_text: str, return_hidden_states: bool = False):
        has_chat_template = bool(getattr(self.tokenizer, "chat_template", None))

        if has_chat_template:
            messages = []
            if self.system_prompt.strip():
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": self.format_user_prompt(input_text)})
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt = (
                f"system: {self.system_prompt}\n\n"
                f"user: {self.format_user_prompt(input_text)}\n\n"
                "assistant:"
            )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(self.model.device)

        if return_hidden_states:
            with torch.inference_mode():
                outputs = self.model(**inputs, output_hidden_states=True)

            hidden_states = tuple(h.detach().cpu() for h in outputs.hidden_states)
            attention_mask = inputs["attention_mask"].cpu()

            return "", hidden_states, attention_mask

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )

        generated_text = self.tokenizer.decode(
            generated_ids[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()
        return generated_text

    def predict_and_parse(self, input_text: str, return_hidden_states: bool = False):

        has_chat_template = bool(getattr(self.tokenizer, "chat_template", None))

        if has_chat_template:
            messages = []
            if self.system_prompt.strip():
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": self.format_user_prompt(input_text)})
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt = (
                f"system: {self.system_prompt}\n\n"
                f"user: {self.format_user_prompt(input_text)}\n\n"
                "assistant:"
            )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(self.model.device)

        if return_hidden_states:
            with torch.inference_mode():
                outputs = self.model(**inputs, output_hidden_states=True)

            hidden_states = tuple(h.detach().cpu() for h in outputs.hidden_states)
            attention_mask = inputs["attention_mask"].cpu()

            return (None, None, "", hidden_states, attention_mask)

        if self.generation_mode == "generation":
            with torch.inference_mode():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                )

            generated_text = self.tokenizer.decode(
                generated_ids[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            ).strip()
            label, explanation = self.parse_output(generated_text, self.output_parse_format)

            return (
                label,
                None,
                explanation,
                {
                    "contains_moralization": label,
                    "raw_output": generated_text,
                    "generation_mode": "generation",
                },
            )

        true_score = self.score_candidate(inputs, "True")
        false_score = self.score_candidate(inputs, "False")
        label = true_score >= false_score
        confidence = float(torch.softmax(torch.tensor([false_score, true_score]), dim=0)[1 if label else 0].item())

        return (
            label,
            round(confidence, 4),
            "",
            {
                "contains_moralization": label,
                "true_logprob": true_score,
                "false_logprob": false_score,
                "generation_mode": "logit",
            },
        )