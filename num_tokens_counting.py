import asyncio
import os

import pandas as pd
import tiktoken
from lightrag.utils import setup_logger
from share.lightrag_system import RagSystem

encoding = tiktoken.encoding_for_model("gpt-4o-mini")

def count_tokens(text):
    return len(encoding.encode(text))

async def main():
    df = pd.read_csv(os.path.join("share", "english", "large", "gpt", "result", "final_answers.csv"))
    num_tokens_dict = {}
    for idx, row in df.iterrows():
        try:
            rag_system = None
            domain = row["label"]
            working_dir = os.path.join("share", "english", "large", "gpt", "graph_data", domain)
            if not os.path.exists(working_dir):
                continue
            rag_system = RagSystem(working_dir=working_dir, llm_model="gpt-4o-mini")
            question = row["input"]
            await rag_system.initialize()
            mode = "hybrid"  # or "local", "global", "naive"
            lightrag_prompt = await rag_system.query(
                question, mode=mode, only_need_prompt=True
            )
            num_tokens = count_tokens(lightrag_prompt)
            # print(f"Domain: {domain} -> number of tokens in the prompt: {num_tokens}")
            num_tokens_dict[domain] = num_tokens
        except Exception as e:
            print(f"An error occurred: {e}")
        finally:
            if rag_system:
                if rag_system.rag:
                    await rag_system.finalize()
                    print("RAG system operations completed.")

    print("Number of tokens in prompts for each domain:")
    for domain, num_tokens in num_tokens_dict.items():
        print(f"Domain: {domain} -> number of tokens in the prompt: {num_tokens}")
if __name__ == "__main__":
    setup_logger("lightrag", level="INFO")
    asyncio.run(main())