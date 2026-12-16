"""
LLM-Client-Wrapper
Einheitliche Verwendung des OpenAI-Formats
Unterstützt: OpenAI, LM Studio, Ollama und andere OpenAI-kompatible APIs
"""

import json
import re
import time
from datetime import datetime
from typing import Optional, Dict, Any, List
from openai import OpenAI

from ..config import Config
from .logger import get_logger

logger = get_logger('mirofish.llm_client')


class LLMClient:
    """LLM客户端 - Unterstützt Cloud- und lokale LLMs"""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        max_retries: Optional[int] = None
    ):
        # Konfiguration basierend auf Provider laden
        llm_config = Config.get_llm_config()
        
        self.api_key = api_key or llm_config['api_key']
        self.base_url = base_url or llm_config['base_url']
        self.model = model or llm_config['model']
        self.provider = Config.LLM_PROVIDER
        # e.g. Gemini 3.x thinks by default and spends the max_tokens budget on it
        self.reasoning_effort = reasoning_effort
        
        # Für lokale LLMs: Dummy-API-Key verwenden falls nicht gesetzt
        if Config.is_local_llm() and (not self.api_key or self.api_key == 'not-needed-for-local-llm'):
            self.api_key = 'lm-studio'  # LM Studio akzeptiert beliebigen String
        
        if not self.api_key:
            raise ValueError(f"LLM_API_KEY nicht konfiguriert (Provider: {self.provider})")
        
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            max_retries=Config.LLM_MAX_RETRIES if max_retries is None else max_retries
        )
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 4096,
        response_format: Optional[Dict] = None
    ) -> str:
        """
        Chat-Anfrage senden
        
        Args:
            messages: Nachrichtenliste
            temperature: Temperaturparameter
            max_tokens: Maximale Token-Anzahl
            response_format: Antwortformat (z.B. JSON-Modus)
            
        Returns:
            Modellantworttext
        """
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        
        if response_format:
            kwargs["response_format"] = response_format
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        
        try:
            response = self.client.chat.completions.create(**kwargs)
            if not response or not response.choices:
                raise ValueError("Modell lieferte eine leere Antwort zurück (keine Choices).")
                
            content = response.choices[0].message.content
            if content is None:
                # Prüfen ob es eine Refusal oder Tool-Calls gibt
                if hasattr(response.choices[0].message, 'refusal') and response.choices[0].message.refusal:
                    raise ValueError(f"Modell hat die Antwort verweigert: {response.choices[0].message.refusal}")
                content = ""
                
            # Einige Modelle (z.B. MiniMax M2.5) enthalten <think>-Überlegungen im content, diese müssen entfernt werden
            content = re.sub(r'<think>[\s\S]*?</think>', '', content).strip()
            return content
        except Exception as e:
            # Detaillierte Fehlermeldung für Debugging
            raise Exception(f"LLM-Anfrage fehlgeschlagen (Provider: {self.provider}, URL: {self.base_url}, Modell: {self.model}): {str(e)}") from e
    
    def chat_json(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        max_tokens: int = 4096
    ) -> Dict[str, Any]:
        """
        Chat-Anfrage senden und JSON zurückgeben
        
        Args:
            messages: Nachrichtenliste
            temperature: Temperaturparameter
            max_tokens: Maximale Token-Anzahl
            
        Returns:
            Geparstes JSON-Objekt
        """
        response = self.chat(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"}
        )
        # Markdown-Codeblock-Markierungen bereinigen
        cleaned_response = response.strip()
        cleaned_response = re.sub(r'^```(?:json)?\s*\n?', '', cleaned_response, flags=re.IGNORECASE)
        cleaned_response = re.sub(r'\n?```\s*$', '', cleaned_response)
        cleaned_response = cleaned_response.strip()

        try:
            return json.loads(cleaned_response)
        except json.JSONDecodeError as err:
            raise ValueError(f"Ungültiges JSON-Format von LLM zurückgegeben: {cleaned_response}") from err
    
    def test_connection(self) -> Dict[str, Any]:
        """
        Testet die Verbindung zum LLM und gibt Status-Informationen zurück
        
        Returns:
            Dict mit Status, Provider, Modell und ggf. Fehlermeldung
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "Say 'OK' and nothing else."}
                ],
                max_tokens=10,
                temperature=0
            )
            
            if not response or not response.choices:
                raise ValueError("Keine Antwort vom Modell erhalten (leere Choices).")
                
            content = response.choices[0].message.content
            
            return {
                "status": "ok",
                "provider": self.provider,
                "model": self.model,
                "base_url": self.base_url,
                "response": content if content is not None else "Leere Antwort"
            }
        except Exception as e:
            return {
                "status": "error",
                "provider": self.provider,
                "model": self.model,
                "base_url": self.base_url,
                "error": str(e)
            }


# Errors after which the next model in the chain should take over
_SKIP_MARKERS = ("PerDay", "RESOURCE_EXHAUSTED", "NOT_FOUND", "no longer available",
                 "UNAVAILABLE", "high demand", "Error code: 503", "Error code: 404")


class FallbackLLMClient:
    """
    Tries several models in order. Free tiers cap requests per model and day
    (e.g. Gemini Flash: 20/day), so a model whose quota is gone is skipped for
    the rest of the day and the next one answers.
    """

    _exhausted: Dict[str, str] = {}  # model -> date (process-wide)
    _cooldown: Dict[str, float] = {}  # model -> unix time until which it is skipped
    COOLDOWN_SECONDS = 90  # per-minute limit (429) or overload (503)

    def __init__(self, candidates: List[LLMClient]):
        self.candidates = candidates

    def _usable(self):
        today = datetime.now().strftime("%Y-%m-%d")
        now = time.time()
        usable = [c for c in self.candidates[:-1]
                  if self._exhausted.get(c.model) != today and self._cooldown.get(c.model, 0) <= now]
        return usable + self.candidates[-1:]  # last one (main LLM) is never skipped

    def _call(self, method, *args, **kwargs):
        last_error = None
        for client in self._usable():
            try:
                return getattr(client, method)(*args, **kwargs)
            except Exception as e:
                text = str(e)
                if client is self.candidates[-1] or not any(m in text for m in _SKIP_MARKERS):
                    raise
                if "PerDay" in text or "NOT_FOUND" in text or "no longer available" in text:
                    self._exhausted[client.model] = datetime.now().strftime("%Y-%m-%d")
                else:
                    self._cooldown[client.model] = time.time() + self.COOLDOWN_SECONDS
                logger.warning(f"Modell {client.model} übersprungen: {text[:160]}")
                last_error = e
        raise last_error

    def chat(self, *args, **kwargs) -> str:
        return self._call("chat", *args, **kwargs)

    def chat_json(self, *args, **kwargs) -> Dict[str, Any]:
        return self._call("chat_json", *args, **kwargs)


def make_report_llm():
    """Report LLM: REPORT_LLM_MODEL_NAME may list several models (comma-separated),
    the main LLM is always the last fallback."""
    if not Config.REPORT_LLM_API_KEY:
        return LLMClient()
    models = [m.strip() for m in (Config.REPORT_LLM_MODEL_NAME or "").split(",") if m.strip()]
    candidates = [
        LLMClient(api_key=Config.REPORT_LLM_API_KEY, base_url=Config.REPORT_LLM_BASE_URL or None,
                  model=m, reasoning_effort=Config.REPORT_LLM_REASONING_EFFORT or None, max_retries=2)
        for m in models
    ]
    return FallbackLLMClient(candidates + [LLMClient()])
