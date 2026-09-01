# Interview Defense: In-Depth Voting & Industry Classification

This guide prepares you to defend the **Dataset Industry Classification** design in a technical interview.

---

## 1. The Core Architecture
Our dataset classification is a **hierarchical hybrid engine** combining rule-based voting, priority overrides, and an LLM tie-breaker.

```
       [ Standardized Columns ]
                  │
                  ▼
      ┌───────────────────────┐
      │  Keyword Tally (0ms)  │  <-- Map columns to Industry Keyword lists
      └───────────────────────┘
                  │
                  ▼
      ┌───────────────────────┐
      │   Tally Assessment    │
      └───────────────────────┘
         /                 \
  (Clear Winner)       (Tie or Zero Score)
       /                     \
      ▼                       ▼
┌───────────┐         ┌─────────────────────────┐
│ Winner ID │         │ LLM Tie-Breaker (Ollama)│ <-- Smart reasoning fallback
└───────────┘         └─────────────────────────┘
      │                       │
      └───────────┬───────────┘
                  │
                  ▼
      ┌───────────────────────┐
      │   Conflict Override   │  <-- Check for policy_id, premium, claims
      │   (HC -> Insurance)   │      to resolve schema overlaps
      └───────────────────────┘
                  │
                  ▼
         [ Final Industry ]
```

---

## 2. Interview Q&A Script

### Q: Why use a voting engine instead of just asking the LLM to classify the industry?
> *"Querying a Large Language Model to classify a dataset by reading its columns takes 3 to 10 seconds of local inference and consumes significant computational resources. Since most schemas contain clear indicator columns (e.g., `balance` for Banking, `well_id` for Petroleum), we built a local **Keyword Voting Engine**.*
>
> *This engine runs a simple dictionary tally over the standardized columns. It executes in **less than 0.1 milliseconds** and is 100% deterministic. This saves local compute power and returns industry classifications instantly for standard data tables."*

### Q: How do you handle cases where the keyword voting engine cannot decide?
> *"If the keyword voting engine results in a **tie** (e.g., two columns vote Banking and two columns vote Petroleum) or a **zero-score** (none of the columns are in our keyword dictionary), the rule-based engine triggers our **LLM Tie-Breaker Fallback** (`classify_industry_llm_fallback`).*
>
> *We send the list of raw columns to our local Ollama instance running `phi3` and ask it to make a direct classification choice. This ensures the LLM's slow reasoning capabilities are only used as a backup when the rules fail."*

### Q: How do you handle datasets that share columns across industries, like Medical Insurance?
> *"Enterprise datasets often have schema overlaps. For example, a **Medical Insurance** dataset contains demographic features like `age`, `gender`, and `blood_type` (Healthcare keywords) alongside financial features like `policy_id`, `premium_amount`, and `claim_amount` (Insurance keywords).*
>
> *A simple keyword tally would misclassify this dataset as Healthcare because of the number of demographic columns. To prevent this, we built a **Conflict Resolver**. If the engine identifies strong insurance indicator columns (such as `policy_id` or `premium_amount`) in the standardized list, it automatically overrides the tally and sets the domain to **Insurance**. This ensures high domain classification accuracy even with overlapping schemas."*
