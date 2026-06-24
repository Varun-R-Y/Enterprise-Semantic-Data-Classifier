#!/usr/bin/env python3
"""
Unified Evaluation and Test Suite for Semantic Column Classifier.
Supports:
1. Fast baseline evaluation (Heuristics + SBERT cosine similarity, LLM mocked).
2. Full evaluation (Heuristics + SBERT + Local LLM).
3. Cached LLM evaluation (batch-fetches LLM answers to speed up execution).
4. Direct model comparison (SBERT baseline vs. Full SBERT + LLM).

Usage:
    python tests/run_tests.py --fast
    python tests/run_tests.py --with-llm
    python tests/run_tests.py --with-llm --cache
    python tests/run_tests.py --compare
"""

import argparse
import json
import os
import sys
import time
import warnings

# Suppress runtime warnings from experimental numpy builds
warnings.filterwarnings("ignore")

# Add project root directory to path to allow importing classifier_core
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    import requests
    import classifier_core
except ImportError as e:
    print(f"[ERROR] Dependency import failed: {e}")
    sys.exit(1)


def load_test_cases():
    test_cases_path = os.path.join(os.path.dirname(__file__), "test_cases.json")
    if not os.path.exists(test_cases_path):
        print(f"[ERROR] Test cases file not found at: {test_cases_path}")
        sys.exit(1)
    with open(test_cases_path, "r", encoding="utf-8") as f:
        return json.load(f)


def mock_llm_fallback():
    """Mock LLM calls in classifier_core to simulate fast heuristics + SBERT baseline."""
    classifier_core.classify_columns_llm_batch = lambda cols: {}
    classifier_core.classify_industry_llm_fallback = lambda cols: "Unknown"


def needs_llm_classification(col):
    """Determine if a column cannot be resolved by lexicals/heuristics and needs LLM."""
    col_norm = classifier_core.normalize(col)
    if col_norm in classifier_core.final_groups:
        return False
    tokens = col_norm.split("_")
    for t in tokens:
        if t in classifier_core.final_groups or t in classifier_core.semantic_map:
            return False
    return True


def robust_parse_json(text):
    text = text.strip()
    if text.startswith("```"):
        import re
        text = re.sub(r"^```(?:json)?\n", "", text)
        text = re.sub(r"\n```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        pass
    import re
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        json_text = match.group()
        try:
            return json.loads(json_text)
        except Exception:
            cleaned = re.sub(r',\s*}', '}', json_text)
            try:
                return json.loads(cleaned)
            except Exception:
                pass
    return None


def build_prompt_batch_compact(columns):
    return f"""
You are an enterprise semantic metadata expert.

Analyze these dataset column names:
{json.dumps(columns)}

Tasks for each column:
1. Predict a standardized semantic label (e.g. loan_amount, customer_id, diagnosis, well_id, premium_amount)
2. Predict ONLY one industry from:
- Banking
- Healthcare
- Insurance
- Petroleum

Return ONLY a valid JSON object mapping the raw column name to a list [standardized_label, industry] exactly, with no explanations or markdown:
{{
    "raw_column_name": ["standardized_label", "Predicted Industry"]
}}
"""


def fetch_llm_batch_custom(cols, url, model):
    if not cols:
        return {}
    prompt = build_prompt_batch_compact(cols)
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_predict": 1024
        }
    }
    try:
        response = requests.post(f"{url}/api/generate", json=payload, timeout=90)
        response.raise_for_status()
        result = response.json()["response"]
        parsed = robust_parse_json(result)
        if parsed and isinstance(parsed, dict):
            converted = {}
            for k, v in parsed.items():
                if isinstance(v, list) and len(v) >= 2:
                    converted[k] = {
                        "expanded": v[0],
                        "industry": v[1]
                    }
            return converted
    except Exception as e:
        print(f"  [WARNING] Ollama connection error for batch: {e}")
    return {}


def prebuild_llm_cache(test_cases, url, model):
    """Scan all test cases, extract unique columns requiring LLM, and build cache."""
    unique_cols = set()
    for tc in test_cases:
        unique_cols.update(tc["cols"])
    unique_cols = list(unique_cols)
    
    llm_cols = [c for c in unique_cols if needs_llm_classification(c)]
    
    print(f"Total Unique Columns in suite: {len(unique_cols)}")
    print(f"Columns requiring LLM classification: {len(llm_cols)}")
    if not llm_cols:
        return {}

    print(f"Pre-classifying columns with local Ollama ({model}) in batches of 20...")
    cache = {}
    batch_size = 20
    for idx in range(0, len(llm_cols), batch_size):
        batch = llm_cols[idx:idx+batch_size]
        print(f"  Processing batch {idx//batch_size + 1} / {len(llm_cols)//batch_size + 1}...")
        batch_results = fetch_llm_batch_custom(batch, url, model)
        if batch_results:
            for k, v in batch_results.items():
                cache[k] = v
                cache[k.lower()] = v
                cache[k.strip()] = v
                cache[k.lower().strip()] = v
        else:
            print("  [WARNING] Empty response or parse error for batch.")
            
    print(f"Pre-built cache successfully with {len(cache)} entries.")
    return cache


def run_evaluation(test_cases):
    """Execute classification pipeline over test cases and return metrics."""
    correct = 0
    unknown = 0
    misclassified = 0
    
    t0 = time.time()
    for tc in test_cases:
        truth = tc["truth"]
        cols = tc["cols"]
        industry, _, _ = classifier_core.process_columns(cols)
        
        if industry == truth:
            correct += 1
        elif industry == "Unknown":
            unknown += 1
        else:
            misclassified += 1
            
    elapsed = time.time() - t0
    accuracy = (correct / len(test_cases)) * 100
    
    return {
        "total": len(test_cases),
        "correct": correct,
        "unknown": unknown,
        "misclassified": misclassified,
        "accuracy": accuracy,
        "elapsed_seconds": elapsed
    }


def main():
    parser = argparse.ArgumentParser(description="Consolidated Evaluation Suite for Semantic Classifier")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fast", action="store_true", help="Run fast baseline (SBERT + heuristics, LLM mocked)")
    group.add_argument("--with-llm", action="store_true", help="Run full classification pipeline with SBERT + LLM")
    group.add_argument("--compare", action="store_true", help="Run baseline and full pipeline side-by-side for comparison")
    
    parser.add_argument("--cache", action="store_true", help="Enable pre-cached LLM queries to speed up execution")
    parser.add_argument("--model", default="phi3", help="Ollama model to use (default: phi3)")
    parser.add_argument("--url", default="http://localhost:11434", help="Ollama endpoint URL")
    parser.add_argument("--output", help="Save test metrics summary to a JSON file")
    parser.add_argument("--no-sbert", action="store_true", help="Bypass SBERT loading to prevent NumPy C-level crashes")
    
    args = parser.parse_args()
    if args.no_sbert:
        os.environ["DISABLE_SBERT"] = "1"
        
    test_cases = load_test_cases()
    
    print("=" * 60)
    print(f"Semantic Column Classifier Evaluation Suite")
    print(f"Loaded {len(test_cases)} test cases from tests/test_cases.json")
    print("=" * 60)

    if args.fast:
        print("[*] Running fast baseline evaluation (SBERT + Heuristics)...")
        mock_llm_fallback()
        results = run_evaluation(test_cases)
        print_report("Baseline Model (SBERT + Heuristics)", results)
        if args.output:
            save_results(args.output, results)

    elif args.with_llm:
        if args.cache:
            print("[*] Building cache with Ollama...")
            cache = prebuild_llm_cache(test_cases, args.url, args.model)
            
            # Patch classifier_core with cached batch function
            def cached_classify_columns_llm_batch(cols):
                res = {}
                for col in cols:
                    val = cache.get(col) or cache.get(col.lower()) or cache.get(col.strip()) or cache.get(col.lower().strip())
                    if val:
                        res[col] = val
                return res
            classifier_core.classify_columns_llm_batch = cached_classify_columns_llm_batch
            
        print("[*] Running full pipeline evaluation (SBERT + LLM)...")
        results = run_evaluation(test_cases)
        print_report("Hybrid Model (SBERT + LLM)", results)
        if args.output:
            save_results(args.output, results)

    elif args.compare:
        print("[*] Part 1: Running baseline SBERT + Heuristics model...")
        
        # Save reference functions to restore later
        original_batch = classifier_core.classify_columns_llm_batch
        original_fallback = classifier_core.classify_industry_llm_fallback
        
        mock_llm_fallback()
        baseline_results = run_evaluation(test_cases)
        
        # Restore original functions
        classifier_core.classify_columns_llm_batch = original_batch
        classifier_core.classify_industry_llm_fallback = original_fallback
        
        print("\n[*] Part 2: Running hybrid SBERT + LLM model...")
        if args.cache:
            cache = prebuild_llm_cache(test_cases, args.url, args.model)
            def cached_classify_columns_llm_batch(cols):
                res = {}
                for col in cols:
                    val = cache.get(col) or cache.get(col.lower()) or cache.get(col.strip()) or cache.get(col.lower().strip())
                    if val:
                        res[col] = val
                return res
            classifier_core.classify_columns_llm_batch = cached_classify_columns_llm_batch
            
        hybrid_results = run_evaluation(test_cases)
        
        print("\n" + "=" * 60)
        print("Model Comparison Summary Report")
        print("=" * 60)
        print(f"{'Metric':<25} | {'Baseline (SBERT only)':<22} | {'Hybrid (SBERT + LLM)':<22}")
        print("-" * 75)
        print(f"{'Accuracy':<25} | {baseline_results['accuracy']:.2f}%{'':<16} | {hybrid_results['accuracy']:.2f}%")
        print(f"{'Correct Classifications':<25} | {baseline_results['correct']}/{baseline_results['total']}{'':<17} | {hybrid_results['correct']}/{hybrid_results['total']}")
        print(f"{'Unknowns':<25} | {baseline_results['unknown']}/{baseline_results['total']}{'':<17} | {hybrid_results['unknown']}/{hybrid_results['total']}")
        print(f"{'Misclassified':<25} | {baseline_results['misclassified']}/{baseline_results['total']}{'':<17} | {hybrid_results['misclassified']}/{hybrid_results['total']}")
        print(f"{'Time Elapsed (s)':<25} | {baseline_results['elapsed_seconds']:.2f}s{'':<16} | {hybrid_results['elapsed_seconds']:.2f}s")
        print("=" * 75)
        
        if args.output:
            save_results(args.output, {"baseline": baseline_results, "hybrid": hybrid_results})


def print_report(title, r):
    print("\n" + "=" * 50)
    print(f"Evaluation Report: {title}")
    print("=" * 50)
    print(f"Total Test Cases: {r['total']}")
    print(f"Correct:          {r['correct']}")
    print(f"Unknown:          {r['unknown']}")
    print(f"Misclassified:    {r['misclassified']}")
    print(f"Accuracy:         {r['accuracy']:.2f}%")
    print(f"Time Elapsed:     {r['elapsed_seconds']:.2f} seconds")
    print("=" * 50)


def save_results(path, data):
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
        print(f"\n[✓] Results saved successfully to: {path}")
    except Exception as e:
        print(f"\n[ERROR] Failed to save results to {path}: {e}")


if __name__ == "__main__":
    main()
