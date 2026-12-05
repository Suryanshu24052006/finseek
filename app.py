"""FinSeek demo (Gradio). Runs on a free CPU Hugging Face Space.

Needs, next to this file: data/fiqa/corpus.jsonl and index/ (embeddings.npy, doc_ids.txt),
both produced by the Colab notebook. Set FINSEEK_MODEL to the fine-tuned model's Hub id.
"""
import os

import gradio as gr
from sentence_transformers import SentenceTransformer

from finseek.data import load_corpus
from finseek.rag import LocalGenerator, answer
from finseek.retrievers import BGE_QUERY_PREFIX, DenseRetriever

MODEL = os.environ.get("FINSEEK_MODEL", "BAAI/bge-small-en-v1.5")
corpus = load_corpus("data/fiqa")
retriever = DenseRetriever(SentenceTransformer(MODEL), query_prefix=BGE_QUERY_PREFIX).load("index")
generator = LocalGenerator(os.environ.get("FINSEEK_LLM", "Qwen/Qwen2.5-0.5B-Instruct"))


def run(question: str, k: int):
    if not question.strip():
        return "Ask a question about personal finance or investing.", ""
    out = answer(question, retriever, corpus, generator, k=int(k))
    cite = out["citations"]
    flag = "citations check: ok" if cite["ok"] else f"citations check: FAILED {cite}"
    srcs = "\n\n".join(f"**[{i + 1}]** (score {s['score']:.3f}) {s['text'][:600]}"
                       for i, s in enumerate(out["sources"]))
    return f"{out['answer']}\n\n_{flag}_", srcs


with gr.Blocks(title="FinSeek") as demo:
    gr.Markdown("# FinSeek\nAnswers from 57,638 FiQA forum answers, retrieved by a fine-tuned embedding model. "
                "General information, not financial advice.")
    q = gr.Textbox(label="Question", placeholder="Should I pay off my car loan early or invest the money?")
    k = gr.Slider(3, 8, value=5, step=1, label="Passages to use")
    go = gr.Button("Answer", variant="primary")
    ans, src = gr.Markdown(), gr.Markdown()
    go.click(run, [q, k], [ans, src])
    gr.Examples(["Is it better to rent or buy a house?", "How do index funds keep fees low?",
                 "What happens to my 401k if I change jobs?"], q)

if __name__ == "__main__":
    demo.launch()
