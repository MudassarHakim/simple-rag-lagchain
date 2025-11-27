
# ==========================================
# 12. RAG Evaluation (Quality Check)
# ==========================================

# Define the Evaluation Prompt
# We ask the LLM to act as a judge and score the response
eval_prompt_template = """
You are an impartial judge evaluating the quality of a RAG system's response.

Your task is to score the response based on two criteria:
1. FAITHFULNESS: Is the answer derived ONLY from the provided context? (No hallucinations)
2. RELEVANCE: Does the answer directly address the user's question?

---
QUESTION: {question}

CONTEXT USED:
{context}

SYSTEM ANSWER:
{answer}
---

Provide your evaluation in the following format:
Score: [1-5] (where 5 is perfect)
Reasoning: [Brief explanation of your score]
"""

eval_prompt = ChatPromptTemplate.from_template(eval_prompt_template)

def evaluate_rag_response(question, answer, retrieved_docs):
    """
    Evaluates the quality of the RAG response using the LLM as a judge.
    """
    # Format the context from the retrieved docs
    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
    
    # Create the evaluation chain
    # We use the same local LLM (gemma3:1b) for evaluation
    # For better results, you might want to use a larger model like llama3 or deepseek-r1
    eval_chain = eval_prompt | llm | StrOutputParser()
    
    # Run evaluation
    print(f"👨‍⚖️ Judge is evaluating the response...\n")
    evaluation = eval_chain.invoke({
        "question": question,
        "context": context_text,
        "answer": answer
    })
    
    return evaluation

# --- Run a Test Evaluation ---

# 1. Ask a question
query_to_eval = "What is the main topic of this document?"
print(f"Query: {query_to_eval}")

# 2. Get the answer and the sources
# We need to run the steps separately to capture the 'docs' for the evaluator
docs = retriever.invoke(query_to_eval)
rag_response = rag_chain.invoke(query_to_eval)

print(f"Answer: {rag_response}\n")

# 3. Evaluate
quality_report = evaluate_rag_response(query_to_eval, rag_response, docs)

print("="*40)
print("EVALUATION REPORT")
print("="*40)
print(quality_report)
