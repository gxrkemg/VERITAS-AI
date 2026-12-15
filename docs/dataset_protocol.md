# VERITAS-AI — Dataset Audit & Experimental Role Protocol

## 1. Selected Benchmarks & Licenses
1. **TruthfulQA (`truthfulqa/truthful_qa`, `generation` split)**
   - **License:** Apache-2.0
   - **Size:** 817 questions (`Adversarial`: 437, `Non-Adversarial`: 380)
   - **Wikipedia Coverage:** 60.6% (495/817 questions include a Wikipedia URL in `source`)
   - **Experimental Role:** Primary stress-test for high-confidence imitative falsehoods and missing-evidence (`NEI`) regimes. Split via `configs/truthfulqa_splits.json` (40% Calibration / 20% Validation / 40% Test).

2. **HaluEval (`pminervini/HaluEval`, `qa` subset)**
   - **License:** Apache-2.0
   - **Size:** 10,000 QA pairs with paired `knowledge` passages and `right_answer` references.
   - **Experimental Role:** Closed-book generation benchmark (1,000 stratified questions) where all gold `knowledge` passages are indexed in FAISS, enabling clean **Oracle Passage vs. Top-k Retrieval** ablations without closed-world corpus penalties.

3. **FEVER (`copenlu/fever_gold_evidence`, `validation` split)**
   - **License:** CC-BY-SA-3.0 (Wikipedia text) / GPL-3.0 (annotations)
   - **Size:** 15,935 claims (`SUPPORTS`: 4,638, `REFUTES`: 4,887, `NOT ENOUGH INFO`: 6,410)
   - **Experimental Role:** Out-of-the-box NLI verifier calibration and diagnostic sanity check (excluded from LLM generator uncertainty evaluation since claims are human-authored).
