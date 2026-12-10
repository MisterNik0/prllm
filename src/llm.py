import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src.qwen import LOCAL_HTTP


class LLM:
    def __init__(self, *, model, provider, temperature, seed, base_url, api_key=None):
        self.model = model
        self.provider = provider
        self.temperature = temperature
        self.seed = seed
        self.base_url = base_url
        self.api_key = api_key
        self.calls = []

    def ask(self, stage, system, prompt, output_schema, *, image_url=None, max_tokens=900):
        user_content = prompt
        if image_url is not None:
            if self.provider != "qwen-local" or not image_url.startswith("data:image/png;base64,"):
                raise ValueError("PDF page images require the local model and an in-memory PNG")
            user_content = [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": prompt},
            ]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user_content}]
        response_format = {"type": "json_object"}
        if self.provider == "qwen-local":
            response_format["schema"] = output_schema
        payload = {
            "model": self.model, "messages": messages, "stream": False,
            "temperature": self.temperature, "seed": self.seed, "max_tokens": max_tokens,
            "response_format": response_format,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.base_url.rstrip("/") + "/chat/completions",
                          data=json.dumps(payload, ensure_ascii=False).encode(), headers=headers)
        call = {"stage": stage}
        self.calls.append(call)
        open_request = LOCAL_HTTP.open if self.provider == "qwen-local" else urlopen
        try:
            with open_request(request, timeout=600 if self.provider == "qwen-local" else 300) as response:
                result = json.load(response)
        except HTTPError as error:
            raise RuntimeError(f"{self.provider} returned HTTP {error.code}") from error
        choice = result["choices"][0]
        content = choice["message"]["content"]
        stop = choice.get("finish_reason")
        call.update(raw_content=content, finish_reason=stop, usage=result.get("usage"),
                    response_model=result.get("model"))
        if stop not in (None, "stop"):
            raise ValueError(f"{stage}: incomplete model response ({stop})")
        if not isinstance(content, str):
            raise ValueError(f"{stage}: model returned no text")
        value = json.loads(content)
        if not isinstance(value, dict):
            raise ValueError(f"{stage}: expected a JSON object")
        return value
