"""Main experiment prompts, reader, and binary answer judge."""

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from .utils import read_json

PROMPTS = read_json(Path(__file__).with_name("prompts.json"))


class LanguageModel:
    def __init__(self, model, workers):
        from openai import OpenAI

        self.client = OpenAI(timeout=120.0, max_retries=3)
        self.model = model
        self.workers = workers

    def infer(self, system, user):
        response = self.client.chat.completions.create(
            model=self.model, temperature=0, max_tokens=4096,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        choice = response.choices[0]
        if choice.message.refusal or not choice.message.content:
            raise RuntimeError(f"Missing completion: {choice.finish_reason}")
        return choice.message.content

    def parallel(self, fn, rows, description):
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(tqdm(pool.map(fn, rows), total=len(rows), desc=description))

    def self_query(self, row):
        question = row["question"]
        response = self.infer(PROMPTS["self_query_prompt"], PROMPTS["user_prompt"].format(input_query=question))
        return dict(id=row["id"], question=question, pseudo_content=f"{question} [SEP] {response.strip()}")

    def answer(self, row):
        context = "\n".join(row["sorted_passage"])
        user = f"{context}\nQuestion: {row['question']}\nThought: "
        text = self.infer(PROMPTS["system_prompt"], user)
        match = re.search(r"Answer:(.*)", text, re.DOTALL | re.IGNORECASE)
        answer = match.group(1).strip() if match else text.strip()
        return dict(row, pred_answer=answer, full_response=text)

    def judge(self, row):
        answer = row["pred_answer"].strip().lower()
        gold = row["gold_answer"]
        aliases = gold if isinstance(gold, list) else [gold]
        if not answer:
            return 0.0
        for alias in aliases:
            if alias is None or not str(alias).strip():
                continue
            prompt = f"""Please evaluate if the generated answer is correct by comparing it with the gold answer.
        Generated answer: {answer}
        Gold answer: {str(alias).strip().lower()}

        The generated answer should be considered correct if it:
        1. Contains the key information from the gold answer
        2. Is factually accurate and consistent with the gold answer
        3. Does not contain any contradicting information

        Respond with ONLY 'correct' or 'incorrect'.
        Response:
        """
            decision = self.infer("You are an expert evaluator. ", prompt).strip().lower()
            if decision not in {"correct", "incorrect"}:
                raise ValueError("Unexpected judge response; expected a binary label")
            if decision == "correct":
                return 1.0
        return 0.0
