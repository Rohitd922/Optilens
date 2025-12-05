import os
from openai import OpenAI

class LLMClient:
    def __init__(self, model: str = "meta-llama/Llama-3.1-8B-Instruct:cerebras"):
        """
        Initializes the OpenAI client pointing to HF Router.
        """
        token = os.environ.get("HUGGINGFACEHUB_API_TOKEN")
        if not token:
            raise ValueError("HUGGINGFACEHUB_API_TOKEN environment variable is not set.")

        self.client = OpenAI(
            base_url="https://router.huggingface.co/v1",
            api_key=token,
        )
        self.model = model

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        """
        Sends a chat request to the HF Inference API.
        """
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=1024,  # Adjust based on report length needs
                temperature=0.3,  # Keep low for factual reporting
            )
            return resp.choices[0].message.content
        except Exception as e:
            return f"Error generating report: {str(e)}"