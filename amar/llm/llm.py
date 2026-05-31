from pydantic import BaseModel, ConfigDict
from openai import OpenAI

class LLM(BaseModel):
    # Allow arbitrary (non-pydantic) types like OpenAI client and extra fields
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
    client: OpenAI = None
    model: str = None
    url: str = None
    apiKey: str = None

    def __init__(self, modelName: str, url: str = None, apiKey: str = None, **data):
        super().__init__(**data)
        self.model = modelName
        self.url = url
        self.apiKey = apiKey

        self.params = {
            "model": self.model,
        }
        # Optionally add url and apiKey if provided
        if self.url:
            self.params["base_url"] = self.url
        if self.apiKey:
            self.params["api_key"] = self.apiKey
            

    def init_client(self):
        # OpenAI accepts api_key and base_url as named params
        self.client = OpenAI(
            api_key=self.apiKey,
            base_url=self.url
        )

    def infer(self, messages: list[dict]) -> dict:
        if self.client is None:
            raise ValueError("Client is not initialized. Call init_client() first.")
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages
            )
            # Assume the model returns both reasoning and final response in some structured format,
            # such as {"reasoning": "...", "final_response": "..."} in the content,
            # or else just returns the full content as 'final_response' without 'reasoning'.
            content = response.choices[0].message.content
            try:
                # Try to parse as if content is a JSON string with both reasoning and final_response
                import json
                parsed_content = json.loads(content)
                reasoning = parsed_content.get("reasoning", "")
                final_response = parsed_content.get("final_response", "")
            except Exception:
                # Fall back: if not JSON, just set reasoning and final_response as the content itself
                reasoning = content
                final_response = content

            return {
                "reasoning": reasoning,
                "final_response": final_response
            }
        except Exception as e:
            raise ValueError(f"Error in inference: {str(e)}")
