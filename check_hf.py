import os
from openai import OpenAI

def main():
    # 1. Initialize the OpenAI client, pointing to the Hugging Face router base URL
    client = OpenAI(
        base_url="https://router.huggingface.co/v1",
        api_key=os.environ["HUGGINGFACEHUB_API_TOKEN"],
    )

    # 2. Define the model (must include a provider suffix like :cerebras or :auto)
    model_id = "meta-llama/Llama-3.1-8B-Instruct:cerebras"

    # 3. Request the chat completion
    resp = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": "You are an expert in linear and non-linear optimization."},
            {"role": "user", "content": "Explain in one sentence what a linear program is."},
        ],
        max_tokens=200,
    )

    print("=== HF router response (using OpenAI client) ===")
    
    # 4. CORRECT ACCESS: Use dot notation to get the content attribute
    print(resp.choices[0].message.content)

if __name__ == "__main__":
    main()