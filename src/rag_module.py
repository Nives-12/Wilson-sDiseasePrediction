from sentence_transformers import SentenceTransformer
import faiss
import os
import numpy as np
from transformers import pipeline

class RAGHelper:
    def __init__(self, docs_path="data/clinical_notes/", model_name='sentence-transformers/all-MiniLM-L6-v2'):
        self.docs_path = docs_path
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.corpus = []
        self.doc_embeddings = None
        self.qa_pipeline = pipeline("text2text-generation", model="t5-base")

    def load_documents(self):
        self.corpus = []
        for fname in os.listdir(self.docs_path):
            if fname.endswith(".txt"):
                with open(os.path.join(self.docs_path, fname), "r") as f:
                    self.corpus.append(f.read())

    def build_index(self):
        self.load_documents()
        self.doc_embeddings = self.model.encode(self.corpus, convert_to_tensor=False)
        self.index = faiss.IndexFlatL2(len(self.doc_embeddings[0]))
        self.index.add(np.array(self.doc_embeddings))

    def query(self, question, top_k=3):
        q_embed = self.model.encode([question])
        D, I = self.index.search(np.array(q_embed), top_k)
        return [self.corpus[i] for i in I[0]]

    def generate_answer(self, question):
        context = " ".join(self.query(question))
        prompt = f"Answer the question based on this context: {context}\n\nQuestion: {question}"
        result = self.qa_pipeline(prompt, max_length=100, do_sample=False)
        return result[0]['generated_text']
