import asyncio
import os
import time
from typing import Literal, Optional

import pandas as pd
from dotenv import load_dotenv  # <-- Add this import
from lightrag import LightRAG, QueryParam  # type: ignore
from lightrag.kg.shared_storage import \
    initialize_pipeline_status  # type: ignore
from lightrag.llm.ollama import ollama_embed  # type: ignore
from lightrag.llm.ollama import ollama_model_complete
from lightrag.llm.openai import gpt_4o_mini_complete, openai_embed
from lightrag.utils import EmbeddingFunc  # type: ignore
from lightrag.utils import setup_logger
from loguru import logger
from tqdm import tqdm

load_dotenv()  # <-- Load environment variables from .env

LLM_MODEL = os.getenv("LLM_MODEL", "llama3.1:latest")  # <-- Get LLM_MODEL value

class RagSystem:
    def __init__(self, working_dir: str, llm_model: str):
        self.working_dir = working_dir
        if not os.path.exists(self.working_dir):
            logger.info(f"Creating working directory: {self.working_dir}")
            os.mkdir(self.working_dir)
        self.rag: Optional[LightRAG] = None
        self.llm_model = llm_model  # Store the LLM model
    
    async def initialize(self):
        """Initialize the RAG system asynchronously."""
        logger.info("Initializing LightRAG system...")
        self.rag = await self.initialize_rag()

    async def initialize_rag(self) -> LightRAG:  
        try:
            if self.llm_model == "llama3.1:latest":
                rag = LightRAG(
                    working_dir=self.working_dir,
                    llm_model_func=ollama_model_complete,
                    llm_model_name="llama3.1:latest",
                    summary_max_tokens=8192,
                    llm_model_kwargs={
                        "host": "http://localhost:11434",
                        "options": {"num_ctx": 8192},
                        "timeout": 300,
                    },
                    embedding_func=EmbeddingFunc(
                        embedding_dim=768,
                        max_token_size=8192,
                        func=lambda texts: ollama_embed(
                            texts,
                            embed_model="nomic-embed-text",
                            host="http://localhost:11434",
                        ),
                    ),
                )
            elif self.llm_model == "gpt-4o-mini":
                if not os.getenv("OPENAI_API_KEY"):
                    logger.error(
                        "Error: OPENAI_API_KEY environment variable is not set. Please set this variable before running the program."
                    )
                    return  # Exit the async function
                rag = LightRAG(
                    working_dir=self.working_dir,
                    embedding_func=openai_embed,
                    llm_model_func=gpt_4o_mini_complete,
                )
            # IMPORTANT: Both initialization calls are required!
            await rag.initialize_storages()  # Initialize storage backends
            await initialize_pipeline_status()  # Initialize processing pipeline
            return rag
        except Exception as e:
            logger.error(f"Error initializing RAG system: {e}")
            raise

    async def insert_text(self, text):
        if self.rag is None:
            raise RuntimeError("RAG system not initialized. Call initialize() first.")
        logger.info("Inserting text into RAG system...")
        try:

            start_time = time.time()
            await self.rag.ainsert(text)
            elapsed_time = time.time() - start_time
            logger.info(f"Insertion took {elapsed_time:.2f} seconds.")
            logger.info("Text inserted successfully.")
            return elapsed_time
        except Exception as e:
            logger.error(f"Error inserting text: {e}")
            raise
    
    async def query(self, question: str, mode: Literal["local", "global", "hybrid", "naive"]="hybrid",
                    top_k=20, chunk_top_k=5, only_need_prompt=False):
        """Perform a query on the RAG system.
        Args:
            question (str): The question to query.
            mode (str): The mode of the query, default is "hybrid".
        """
        if self.rag is None:
            raise RuntimeError("RAG system not initialized. Call initialize() first.")
        logger.info(f"Querying RAG system with question: {question}")
        try:
            result = await self.rag.aquery(
                question,
                param=QueryParam(mode=mode, top_k=top_k, chunk_top_k=chunk_top_k, 
                                 enable_rerank=False, only_need_prompt=only_need_prompt)
            )
            logger.info("Query completed successfully.")
            return result
        except Exception as e:
            logger.error(f"Error during query: {e}")
            raise

    async def finalize(self):
        """Finalize the RAG system, cleaning up resources."""
        logger.info("Finalizing RAG system...")
        try:
            if self.rag:
                await self.rag.finalize_storages()
                logger.info("RAG system finalized successfully.")
        except Exception as e:
            logger.error(f"Error finalizing RAG system: {e}")
            raise


# Example usage
# async def main():
    # df = pd.read_csv("./share/gpt_samples.csv")
    # for idx, row in df.iterrows():
    #     print(f"Processing row {idx + 1}/{len(df)}: {row['label']}")
    #     working_dir = f"./share/{row['label']}"
    #     rag_system = RagSystem(working_dir, LLM_MODEL)
    #     try:
    #         # Initialize the RAG system
    #         await rag_system.initialize()
            
    #         # Example text to insert
    #         context = row["context"]
    #         graph_construction_time = await rag_system.insert_text(context)
    #         df.at[idx, "graph_construction_time"] = graph_construction_time 

    #         # Example query
    #         question = row["input"]
    #         mode = "hybrid"  # or "local", "global", "naive"
    #         answer = await rag_system.query(question, mode=mode)
    #         df.at[idx, "answers"] = answer
    #         df.to_csv("./share/gpt_samples_with_answers.csv", index=False)
    #         logger.info(f"Answer for label {row['label']} has been written in the DataFrame.")
    #         await rag_system.finalize()  # Clean up current RAG instance
    #     except Exception as e:
    #         logger.error(f"An error occurred: {e}")
    #     finally:
    #         if rag_system.rag:
    #             await rag_system.finalize()
    #             logger.info("RAG system operations completed.")


async def main():
    logger.info(f"Using LLM model: {LLM_MODEL}")
    
    df = pd.read_csv(os.path.join("share", "english", "large", "ultradomain_20samples_max.csv"))
    for idx, row in tqdm(df.iterrows(), total=df.shape[0]):
        context = row["context"]
        question = row["input"]
        gold_answers = row["answers"]
        domain = row["label"]
        logger.info(f"Processing row {idx + 1}/{len(df)}: {domain}")
        working_dir = os.path.join("share", "english", "large", "llama", "graph_data", domain)
        rag_system = RagSystem(working_dir, LLM_MODEL)
        try:
            # Initialize the RAG system
            await rag_system.initialize()

            graph_construction_time = await rag_system.insert_text(context)
            df.at[idx, "graph_construction_time"] = graph_construction_time

            mode = "hybrid"  # or "local", "global", "naive"
            answer = await rag_system.query(question, mode=mode, 
                                            only_need_prompt=False)
            
            df.at[idx, "llama_answers"] = answer

        except Exception as e:
            logger.error(f"An error occurred: {e}")
        finally:
            if rag_system.rag:
                await rag_system.finalize()
                logger.info("RAG system operations completed.")
        df.to_csv(os.path.join("share", "english", "large", "llama", "result", "final_answers.csv"), index=False)
        time.sleep(30)


if __name__ == "__main__":
    setup_logger("lightrag", level="INFO")
    asyncio.run(main())