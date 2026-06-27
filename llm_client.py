import json
import logging
import time
import os
from typing import Dict, Any, Optional

from openai import OpenAI
import google.genai as genai
from google.genai import types

class LLMClient:
    """
    Production-ready LLM client supporting Google Gemini and Ollama (via OpenAI SDK).
    """

    def __init__(
        self,
        provider: str = "groq",
        model: str = "llama-3.3-70b-versatile",
        base_url: str = "https://api.groq.com/openai/v1",
        api_key: Optional[str] = "PUT_YOUR_GROQ_API_KEY_HERE",
        max_retries: int = 5,
        requests_per_minute: int = 14,
    ):
        self.provider = provider.lower()
        self.model = model
        self.base_url = base_url
        self.max_retries = max_retries
        self.min_delay = 60.0 / requests_per_minute if requests_per_minute > 0 else 0.0
        self.last_request_time = 0.0
        self.last_usage = {"input_tokens": 0, "output_tokens": 0,
                           "cache_hit_tokens": 0, "cache_miss_tokens": 0}

        # Context window for local backends (Ollama). The chapter prompt budget is ~8k tokens of
        # INPUT plus a large JSON OUTPUT, so the old hard-coded 8192 silently truncated prompts.
        # Configurable via LLM_NUM_CTX; default raised to 16384. Bump higher on big rented GPUs.
        try:
            self.num_ctx = int(os.environ.get("LLM_NUM_CTX", "16384"))
        except (TypeError, ValueError):
            self.num_ctx = 16384

        if self.provider == "gemini":
            gemini_key = api_key or os.environ.get("GEMINI_API_KEY")
            if not gemini_key:
                raise ValueError("GEMINI_API_KEY environment variable or api_key parameter is required for Gemini.")
            self.gemini_client = genai.Client(api_key=gemini_key)
            self.gemini_key = gemini_key
            self.gemini_model = self.model
        elif self.provider == "ollama":
            # Native Ollama API does not use the OpenAI client
            self.client = "ollama_native"
        elif self.provider == "openrouter":
            # Uses OpenAI SDK exactly like Ollama, but points to OpenRouter
            or_key = api_key or os.environ.get("OPENROUTER_API_KEY")
            if not or_key or or_key == "PUT_YOUR_OPENROUTER_API_KEY_HERE":
                raise ValueError("An OpenRouter API key is required. Get one at openrouter.ai")
            self.client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=or_key,
                timeout=300.0,
            )
        elif self.provider == "groq":
            groq_key = api_key or os.environ.get("GROQ_API_KEY")
            if not groq_key or groq_key == "PUT_YOUR_GROQ_API_KEY_HERE":
                raise ValueError("A Groq API key is required. Get one at console.groq.com")
            self.client = OpenAI(
                base_url=base_url,
                api_key=groq_key,
                timeout=120.0,
            )
        elif self.provider == "deepseek":
            # DeepSeek is OpenAI-SDK compatible. `deepseek-chat` = non-thinking mode of
            # deepseek-v4-flash (the legacy name is deprecated 2026-07-24; switch to the
            # explicit model id before then). JSON mode requires the word "json" in the
            # prompt and can rarely return empty content — _parse_json/_repair_json cover it.
            ds_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
            if not ds_key or ds_key == "PUT_YOUR_DEEPSEEK_API_KEY_HERE":
                raise ValueError("A DeepSeek API key is required. Get one at platform.deepseek.com")
            self.client = OpenAI(
                base_url=base_url or "https://api.deepseek.com",
                api_key=ds_key,
                timeout=300.0,
            )
        else:
            raise ValueError(f"Unknown provider: {provider}")

    # ---------------------------------------------------------
    # USAGE CAPTURE
    # ---------------------------------------------------------

    def _capture_usage(self, usage):
        """Populate self.last_usage from an OpenAI-style usage object. Also captures DeepSeek's
        prompt-cache breakdown (prompt_cache_hit_tokens / prompt_cache_miss_tokens) when present —
        cache hits are billed ~10x cheaper, so this is how we verify the caching is working."""
        if not usage:
            return
        extra = getattr(usage, "model_extra", None) or {}
        def _g(attr):
            v = getattr(usage, attr, None)
            return extra.get(attr) if v is None else v
        self.last_usage["input_tokens"] = _g("prompt_tokens") or 0
        self.last_usage["output_tokens"] = _g("completion_tokens") or 0
        self.last_usage["cache_hit_tokens"] = _g("prompt_cache_hit_tokens") or 0
        self.last_usage["cache_miss_tokens"] = _g("prompt_cache_miss_tokens") or 0

    # ---------------------------------------------------------
    # PUBLIC METHOD
    # ---------------------------------------------------------

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
    ) -> str:
        """
        Generate plain text (no JSON constraints).
        """
        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                # We reuse the internal call but we need to ensure JSON mode isn't forced.
                # However, _call_llm forces json. Let's make _call_llm configurable.
                raw_response = self._call_llm(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    json_mode=False
                )
                return raw_response
            except Exception as e:
                last_error = str(e)
                logging.warning(f"[Attempt {attempt}/{self.max_retries}] Failed text generation: {e}")
                time.sleep(2 ** (attempt - 1))
                
        raise RuntimeError(f"Text generation failed: {last_error}")

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        validator_func = None,
        response_model = None
    ):
        """
        Generate validated JSON.
        Uses Instructor for structured outputs and native response_schema for Gemini.
        """
        last_error = None
        
        for attempt in range(1, self.max_retries + 1):
            try:
                # Enforce rate limit
                if self.min_delay > 0:
                    elapsed = time.time() - self.last_request_time
                    if elapsed < self.min_delay:
                        time.sleep(self.min_delay - elapsed)

                if response_model is not None:
                    if self.provider == "gemini":
                        import instructor
                        import google.generativeai as genai_old
                        genai_old.configure(api_key=self.gemini_key)
                        model = genai_old.GenerativeModel(self.gemini_model)
                        
                        # instructor handles complex Pydantic schema conversion (like discriminators) better than native genai
                        client = instructor.from_gemini(model, mode=instructor.Mode.GEMINI_JSON)
                        resp = client.chat.completions.create(
                            messages=[
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt}
                            ],
                            response_model=response_model,
                            max_retries=1
                        )
                        self.last_request_time = time.time()
                        return resp
                        
                    elif self.provider in ("openrouter", "groq", "deepseek"):
                        import instructor
                        client = instructor.from_openai(self.client, mode=instructor.Mode.JSON)
                        resp, completion = client.chat.completions.create_with_completion(
                            model=self.model,
                            messages=[
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt}
                            ],
                            response_model=response_model,
                            max_retries=1, # we handle outer retries
                            temperature=temperature
                        )
                        self._capture_usage(getattr(completion, "usage", None))
                        self.last_request_time = time.time()
                        return resp

                # Fallback to manual prompt parsing if no response_model or Ollama
                kwargs = {}
                if response_model is not None:
                    kwargs["json_schema"] = response_model.model_json_schema()
                
                raw_response = self._call_llm(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    json_mode=True,
                    extra_kwargs=kwargs
                )
                
                parsed = self._parse_json(raw_response)
                if response_model is not None:
                    return response_model.model_validate(parsed)
                if validator_func:
                    validator_func(parsed)
                return parsed
                    
            except Exception as e:
                last_error = str(e)
                error_msg = last_error.lower()
                logging.warning(f"[Attempt {attempt}/{self.max_retries}] LLM Validation Failed! (Auto-retrying to fix JSON, please don't stop the script): {str(e)[:250]}...")
                
                if "429" in error_msg or "rate limit" in error_msg:
                    logging.info("Rate limit hit. Sleeping for 60 seconds to let token bucket refill...")
                    time.sleep(60)
                else:
                    time.sleep(2 ** (attempt - 1))

        raise RuntimeError(
            f"LLM failed after {self.max_retries} attempts.\nLast Error: {last_error}"
        )

    # ---------------------------------------------------------
    # INTERNAL
    # ---------------------------------------------------------

    def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool = True,
        extra_kwargs: dict = None
    ) -> str:
        if extra_kwargs is None:
            extra_kwargs = {}
        
        # Enforce rate limit
        if self.min_delay > 0:
            elapsed = time.time() - self.last_request_time
            if elapsed < self.min_delay:
                time.sleep(self.min_delay - elapsed)

        if self.provider == "gemini":
            prompt = f"{system_prompt}\n\n{user_prompt}"
            config = types.GenerateContentConfig(temperature=temperature)
            if json_mode:
                config.response_mime_type = "application/json"
                
            response = self.gemini_client.models.generate_content(
                model=self.gemini_model,
                contents=prompt,
                config=config
            )
            self.last_request_time = time.time()
            if hasattr(response, "usage_metadata") and response.usage_metadata:
                self.last_usage["input_tokens"] = response.usage_metadata.prompt_token_count
                self.last_usage["output_tokens"] = response.usage_metadata.candidates_token_count
            return response.text

        elif self.provider in ("ollama", "openrouter", "groq", "deepseek"):
            extra_kwargs = {}
            if self.provider == "ollama":
                # Use native Ollama API to guarantee num_ctx is respected
                url = self.base_url.replace("/v1", "/api/chat")
                payload = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "options": {
                        "num_ctx": self.num_ctx,
                        "temperature": temperature
                    },
                    "stream": False
                }
                if json_mode:
                    # Ollama's native grammar engine crashes/hallucinates on massive Pydantic discriminated unions.
                    # Standard "json" mode + our few-shot prompt works flawlessly.
                    payload["format"] = "json"
                
                
                import requests
                req_resp = requests.post(url, json=payload, timeout=180.0)
                req_resp.raise_for_status()
                data = req_resp.json()
                
                response_text = data.get("message", {}).get("content", "")
                self.last_usage["input_tokens"] = data.get("prompt_eval_count", 0)
                self.last_usage["output_tokens"] = data.get("eval_count", 0)
            else:
                if json_mode:
                    extra_kwargs["response_format"] = {"type": "json_object"}
                    
                response = self.client.chat.completions.create(
                    model=self.model,
                    temperature=temperature,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    **extra_kwargs
                )
                response_text = response.choices[0].message.content
                if hasattr(response, "usage") and response.usage:
                    self._capture_usage(response.usage)

        self.last_request_time = time.time()
        return response_text

    # ---------------------------------------------------------

    def _parse_json(
        self,
        raw_text: str,
    ) -> Dict[str, Any]:
        try:
            return json.loads(raw_text)
        except json.JSONDecodeError:
            logging.warning("Malformed JSON received. Attempting repair...")
            repaired = self._repair_json(raw_text)
            return json.loads(repaired)

    # ---------------------------------------------------------

    def _repair_json(
        self,
        broken_json: str,
    ) -> str:
        """
        Ask model to repair malformed JSON.
        """
        repair_prompt = f"Fix the following JSON. Return ONLY valid JSON. BROKEN JSON:\n\n{broken_json}"

        if self.provider == "gemini":
            response = self.gemini_client.models.generate_content(
                model=self.gemini_model,
                contents=f"Repair malformed JSON.\n\n{repair_prompt}",
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json"
                )
            )
            response_text = response.text
        elif self.provider == "ollama":
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": "Repair malformed JSON."},
                    {"role": "user", "content": repair_prompt},
                ],
                extra_body={
                    "options": {
                        "num_ctx": self.num_ctx
                    }
                }
            )
            response_text = response.choices[0].message.content

        self.last_request_time = time.time()
        return response_text
